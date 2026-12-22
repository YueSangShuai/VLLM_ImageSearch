#!/usr/bin/env python3
"""板子失联时用：扫给定 IP 列表，找 pi 可登录且是 aarch64 / 有 /home/web_vllm_rknn 的机器。
用法: python3 find_board.py [ip.ip.ip.ip ...]（缺省扫 10.8.18.0/24 里 ping 通的）
口令不再明文入库：从环境变量 BOARD_PASS 取，未设则交互式输入一次（getpass）。
  ⚠️ BOARD_PASS 是内网调试机临时口令，勿写入任何入库文件/CI 变量（#78/#188）。
主机密钥：默认对本内网扫描放宽（StrictHostKeyChecking=no，调试机重装会换 key）；
  共享网段担心中间人时设 BOARD_STRICT_HOSTKEY=1 走 known_hosts 校验（#79）。"""
import sys, os, getpass, pexpect, subprocess

# 只在确实遇到 Password: 提示时才用；命中提示前惰性取一次（见 probe 的 global）
PWD = os.environ.get("BOARD_PASS")
_STRICT = os.environ.get("BOARD_STRICT_HOSTKEY") == "1"
_HOSTKEY_OPTS = ("-o StrictHostKeyChecking=yes" if _STRICT else
                 "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null")

CAND = sys.argv[1:]
if not CAND:
    # #80：ping 超时/无 ICMP 权限都给出可操作提示，而不是抛穿或误报「板子死了」
    try:
        r = subprocess.run(
            "seq 1 254 | xargs -P64 -I{} sh -c 'ping -c1 -W1 -w2 10.8.18.{} >/dev/null 2>&1 && echo 10.8.18.{}'",
            shell=True, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        sys.exit("ping 扫描超时，请手动传入 IP：python3 find_board.py <ip> ...")
    CAND = r.stdout.split()
    if not CAND:
        sys.exit("/24 内无一 ping 通：无 ICMP 权限（ping 需 setuid/CAP_NET_RAW）？"
                 "或板子在别的网段，请手动传 IP")

def probe(ip):
    cmd = (f"ssh {_HOSTKEY_OPTS} "
           f"-o ConnectTimeout=5 -o PreferredAuthentications=password "
           f"-o PubkeyAuthentication=no pi@{ip} "
           f"'uname -m; hostname; ls -d /home/web_vllm_rknn 2>/dev/null'")
    sp = pexpect.spawn(cmd, encoding="utf-8", timeout=12)
    try:
        i = sp.expect([r"[Pp]assword:", pexpect.EOF, pexpect.TIMEOUT])
        head = sp.before or ""          # 密码提示前：banner / Permission denied 行
        if i == 0:
            global PWD
            if PWD is None:
                PWD = getpass.getpass("board password (user pi): ")
            sp.setecho(False)            # 关闭回显，口令不会混进采集到的输出
            sp.sendline(PWD)
            # #81：密码发送后的完整回显（uname/hostname/ls 结果）必须累积；
            # 旧实现只取提示符之前的 before，"aarch64" 永不命中、在线板被误判成死机。
            sp.expect([pexpect.EOF, pexpect.TIMEOUT], timeout=12)
        out = (head + (sp.before or "")).strip()
        if PWD:
            out = "\n".join(l for l in out.splitlines() if PWD.strip() not in l)
        return out
    finally:
        sp.close(force=True)             # #79：超时/异常路径也回收，不留僵尸 ssh

hits = []
for ip in CAND:
    out = probe(ip)
    low = out.lower()
    # #189：按行精确判定——剔除含 "uname -m" 的命令回显行，arch 只与整行比对，
    # 部署目录要求整行等于 ls 的打印（避免命令文本回显被当成命中）
    lines = [l.strip() for l in out.splitlines()
             if l.strip() and "uname -m" not in l]
    arch = next((l for l in lines if l in ("aarch64", "x86_64")), "")
    if arch == "aarch64" or "/home/web_vllm_rknn" in lines:
        hits.append((ip, out))
        print(f"*** 候选命中 {ip}: {out.replace(chr(10), ' | ')}")
    elif "denied" in low:
        print(f"{ip}: 密码不对")
    elif out:
        print(f"{ip}: {out[:100]}")

if not hits:
    print("未找到：候选里没有 aarch64/部署目录命中的机器。"
          "确认 BOARD_PASS 正确；板子可能关机/死机/在别的网段（可直接传 IP 重试）。")

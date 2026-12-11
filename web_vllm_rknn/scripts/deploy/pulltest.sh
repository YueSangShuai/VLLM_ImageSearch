#!/bin/bash
# 六路常驻式拉流并行测试：测首字节耗时 + 25s 内出帧量（模拟服务的 persistent 拉流参数）
pull() {
  name=$1; url=$2
  rm -f /tmp/out_$name /tmp/err_$name
  t0=$(date +%s%3N)
  ( timeout 25 ffmpeg -loglevel error -rtsp_transport tcp -stimeout 5000000 -i "$url" \
      -q:v 5 -f image2pipe -vcodec mjpeg pipe:1 2>/tmp/err_$name \
    | dd of=/tmp/out_$name bs=4096 count=48 status=none ) &
  pid=$!
  t1=""
  while kill -0 $pid 2>/dev/null; do
    if [ -s /tmp/out_$name ]; then t1=$(date +%s%3N); break; fi
    sleep 0.2
  done
  wait $pid 2>/dev/null
  sz=$(stat -c %s /tmp/out_$name 2>/dev/null || echo 0)
  if [ -n "$t1" ]; then
    echo "$name FIRSTBYTE $((t1-t0))ms bytes25s=$sz"
  else
    echo "$name NO_DATA stderr=$(head -c 160 /tmp/err_$name)"
  fi
}
pull cam11_ "rtsp://admin:zkteco1234@10.8.66.11:554/ch01_sub" &
pull cam18_ "rtsp://admin:12345678@10.8.66.18:554/media/live/1/2" &
pull cam15_ "rtsp://admin:12345678@10.8.66.15:554/media/live/1/2" &
pull cam113 "rtsp://admin:12345678@10.8.67.113:554/ch01_sub.264" &
pull cam202 "rtsp://admin:12345678@10.8.66.202:554/ch01_sub" &
pull cam199 "rtsp://admin:12345678@10.8.66.199:554/ch01_sub.264" &
wait
echo DONE

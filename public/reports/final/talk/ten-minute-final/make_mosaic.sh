#!/usr/bin/env bash
# Grid videos for slides 7 and 9: a web slide plays at most 4 videos at once, so the small clips are one video.
# Each tile sits where its clip was on the slide; gaps use the slide background #EEF1F6; every clip loops to 20 s.
# usage: make_mosaic.sh <ffmpeg> <src-dir with media5..16.mp4 from the v5 .pptx> <out-dir>
FF=$1; SRC=$2; OUT=$3
mk(){ out=$1; W=$2; H=$3; TW=$4; TH=$5; shift 5; ins=""; fil="color=c=0xEEF1F6:s=${W}x${H}:r=30:d=20[bg];"; prev=bg; i=0
 for spec in "$@"; do f=${spec%%@*}; xy=${spec#*@}; x=${xy%,*}; y=${xy#*,}; ins="$ins -stream_loop -1 -t 20 -i $SRC/$f.mp4"
  fil="$fil[$i:v]fps=30,scale=${TW}:${TH}:flags=lanczos,setsar=1[v$i];[$prev][v$i]overlay=$x:$y:shortest=0[o$i];"; prev=o$i; i=$((i+1)); done
 "$FF" -y -loglevel error $ins -filter_complex "${fil%;}" -map "[$prev]" -t 20 -c:v libx264 -pix_fmt yuv420p -crf 23 -movflags +faststart -an $OUT/$out.mp4
 "$FF" -y -loglevel error -ss 3 -i $OUT/$out.mp4 -frames:v 1 -q:v 3 $OUT/p_$out.jpg; }
mk m_mapres 1308 900 408 382 media5@0,0 media6@450,0 media7@900,0 media8@0,518 media9@450,518 media10@900,518
mk m_repair 1140 948 440 412 media13@0,0 media14@700,0 media15@0,536 media16@700,536

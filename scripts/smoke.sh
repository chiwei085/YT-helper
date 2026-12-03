#!/usr/bin/env bash
# Live smoke test: compare the built-in backends with yt-dlp on fixed URLs.
# Unit tests replay recorded responses and cannot notice a site changing;
# this can. Run it before a release and whenever downloads start failing.
set -u
urls=(
  "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
  "https://www.youtube.com/watch?v=jNQXAC9IVRw"
  "https://www.youtube.com/watch?v=arj7oStGLkU"
  "https://www.youtube.com/playlist?list=PLY5cA9i1xtLVpb9Lbbo5toMnfsWR2OT9Y"
  "https://www.bilibili.com/video/BV1xx411c7mD"
  "https://www.bilibili.com/video/BV1FR1azREux?p=2"
)
failed=0
for url in "${urls[@]}"; do
  echo "== $url"
  uv run yt-helper check "$url" || failed=$((failed + 1))
done
echo "$failed of ${#urls[@]} failed"
exit "$failed"

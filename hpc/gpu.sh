gpu_ready() {
    "$PY" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; assert torch.cuda.get_device_capability() >= (8,0), "Ampere+ GPU required"; assert torch.cuda.get_device_properties(0).total_memory >= 23 * 1024**3, "24 GB GPU required"; print(torch.cuda.get_device_name())'
}
start_tunnel() {
    local port="$1" log="hpc/logs/tunnel-$2.log" url=""
    hpc/bin/cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$port" >"$log" 2>&1 &
    TUNNEL_PID=$!
    for _ in $(seq 1 60); do
        url="$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$log" | head -n 1 || true)"
        [ -n "$url" ] && break
        kill -0 "$TUNNEL_PID" 2>/dev/null || break
        sleep 2
    done
    if [ -z "$url" ]; then stop_tunnel; return 1; fi
    export IMAGE_HOST_URL="$url"
}
stop_tunnel() {
    [ -z "${TUNNEL_PID:-}" ] || kill "$TUNNEL_PID" 2>/dev/null || true
    TUNNEL_PID=""
}

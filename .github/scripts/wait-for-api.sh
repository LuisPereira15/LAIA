#!/usr/bin/env bash
set -euo pipefail

url=$1
container=$2
timeout=${3:-300}
deadline=$((SECONDS + timeout))

echo "Waiting up to ${timeout}s for $url" >&2
while (( SECONDS < deadline )); do
    if health=$(curl --fail --silent --max-time 3 "$url"); then
        printf '%s\n' "$health"
        exit 0
    fi
    state=$(docker inspect --format '{{.State.Status}}' "$container" 2>/dev/null || true)
    if [[ "$state" != running ]]; then
        echo "Container stopped or unavailable (state: ${state:-missing})" >&2
        break
    fi
    sleep 2
done

echo "API did not become ready: $url" >&2
docker inspect --format 'status={{.State.Status}} exit={{.State.ExitCode}} oom={{.State.OOMKilled}}' "$container" >&2 || true
docker logs --tail 60 "$container" >&2 || true
exit 1

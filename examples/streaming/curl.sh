#!/bin/sh
# Raw SSE with curl: OpenAI chunk format, ends with `data: [DONE]`.
# Cancel from another shell: curl -X POST $NANO/api/v1/requests/demo-1/cancel
NANO=${NANO_URL:-http://127.0.0.1:8690}
MODEL=${1:-auto}
curl -sN "$NANO/v1/chat/completions" \
  -H 'content-type: application/json' \
  -H 'x-request-id: demo-1' \
  ${JAFARI_NANO_API_KEY:+-H "authorization: Bearer $JAFARI_NANO_API_KEY"} \
  -d "{\"model\":\"$MODEL\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Count to five.\"}]}"

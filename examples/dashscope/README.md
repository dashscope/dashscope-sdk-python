# Alibaba Qwen (DashScope): publish each model's facts in its compatible-mode listing

- Upstream spec: Model Studio / QwenCloud API reference
  https://docs.qwencloud.com (OpenAI-compatible `compatible-mode/v1` base URLs
  per region); SDKs `dashscope/dashscope-sdk-python`, `dashscope/dashscope-sdk-java`.
- Deliverables: `client/check.ts` (reference client, bun/node) and `server/`
  (a listing item whose `describedby` carries a model-layer facts document in
  the published shape, contract H4; fixture limits are illustrative).
- Integration point (host side): the compatible-mode models listing — one
  descriptor per item from the route's own facts (H1-H5); client precedence
  is C4.
- Verification: `bun client/check.ts server/listing.json qwen-max` prints
  `{"model":"qwen-max","layer":"model","context":131072,"output":8192}` with
  digest and size verified.

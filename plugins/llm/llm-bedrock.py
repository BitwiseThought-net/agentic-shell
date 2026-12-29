"""Amazon Bedrock via the Converse API: POST https://bedrock-runtime.<region>.amazonaws.com/model/<id>/converse

Authentication (either):
  * a Bedrock API key:  AWS_BEARER_TOKEN_BEDROCK   (sent as a Bearer token), or
  * AWS credentials:    AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY [+ AWS_SESSION_TOKEN]  (Signature V4,
    signed here with the standard library; no boto3 needed).
Settings: AWS_REGION (or AWS_DEFAULT_REGION), BEDROCK_MODEL_ID (the model or inference-profile id; the
per-agent `model` option works too), BEDROCK_ENDPOINT (override), BEDROCK_TIMEOUT, BEDROCK_MAX_TOKENS,
BEDROCK_TEMPERATURE.
"""
import datetime
import hashlib
import hmac
import json
import urllib.parse

from agentic_shell.llm.base import OpenAICompatibleProvider, as_messages


def _sign(key, message):
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()


def sigv4_headers(method, url, region, service, access_key, secret_key, session_token=None,
                  payload=b"", amz_date=None):
    """AWS Signature Version 4 headers (Authorization, x-amz-date, optional x-amz-security-token).

    Signs host + x-amz-date (+ the session token). ``url`` must carry the path exactly as it will be sent
    (already percent-encoded); like every non-S3 service the path is encoded once more for signing.
    """
    parts = urllib.parse.urlsplit(url)
    amz_date = amz_date or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    date = amz_date[:8]
    host = parts.hostname + (f":{parts.port}" if parts.port and parts.port not in (80, 443) else "")
    canonical_uri = urllib.parse.quote(parts.path or "/", safe="/-_.~")
    query = sorted((urllib.parse.quote(k, safe="-_.~"), urllib.parse.quote(v, safe="-_.~"))
                   for k, v in urllib.parse.parse_qsl(parts.query, keep_blank_values=True))
    canonical_query = "&".join(f"{k}={v}" for k, v in query)
    headers = {"host": host, "x-amz-date": amz_date}
    if session_token:
        headers["x-amz-security-token"] = session_token
    names = sorted(headers)
    canonical_headers = "".join(f"{n}:{headers[n].strip()}\n" for n in names)
    signed_headers = ";".join(names)
    payload_hash = hashlib.sha256(payload).hexdigest()
    canonical_request = "\n".join([method, canonical_uri, canonical_query, canonical_headers, signed_headers, payload_hash])
    scope = f"{date}/{region}/{service}/aws4_request"
    string_to_sign = "\n".join(["AWS4-HMAC-SHA256", amz_date, scope, hashlib.sha256(canonical_request.encode("utf-8")).hexdigest()])
    key = _sign(_sign(_sign(_sign(("AWS4" + secret_key).encode("utf-8"), date), region), service), "aws4_request")
    signature = hmac.new(key, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    result = {"x-amz-date": amz_date,
              "Authorization": f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders={signed_headers}, Signature={signature}"}
    if session_token:
        result["x-amz-security-token"] = session_token
    return result


class BedrockProvider(OpenAICompatibleProvider):
    name = "bedrock"
    label = "Amazon Bedrock"
    description = "Amazon Bedrock Converse API (Bedrock API key or AWS credentials)"
    model_key = "BEDROCK_MODEL_ID"
    timeout_key = "BEDROCK_TIMEOUT"
    max_tokens_key = "BEDROCK_MAX_TOKENS"
    temperature_key = "BEDROCK_TEMPERATURE"
    api_key_keys = ("AWS_BEARER_TOKEN_BEDROCK",)
    needs_key = False  # either auth mode is fine; checked in config_problem

    def setup(self):
        super().setup()
        cfg = self.config
        self.region = cfg.first(("AWS_REGION", "AWS_DEFAULT_REGION"))
        self.access_key = cfg.first(("AWS_ACCESS_KEY_ID",))
        self.secret_key = cfg.first(("AWS_SECRET_ACCESS_KEY",))
        self.session_token = cfg.first(("AWS_SESSION_TOKEN",))

    def resolve_base(self):
        override = str(self.config.get("BEDROCK_ENDPOINT", "", env=True, option="base_url")).strip().rstrip("/")
        if override:
            return override
        region = self.config.first(("AWS_REGION", "AWS_DEFAULT_REGION"))
        return f"https://bedrock-runtime.{region}.amazonaws.com" if region else ""

    def secrets(self):
        return [s for s in (self.api_key, self.secret_key, self.session_token) if s]

    def auth_mode(self):
        if self.api_key:
            return "Bedrock API key"
        if self.access_key and self.secret_key:
            return "AWS credentials (Signature V4)"
        return ""

    def config_problem(self):
        if not self.base:
            return "ERROR_CONFIG: Amazon Bedrock needs a region (AWS_REGION) or BEDROCK_ENDPOINT."
        if not self.auth_mode():
            return ("ERROR_CONFIG: Amazon Bedrock needs AWS_BEARER_TOKEN_BEDROCK, or AWS_ACCESS_KEY_ID and "
                    "AWS_SECRET_ACCESS_KEY.")
        if not self.model:
            return "ERROR_CONFIG: Amazon Bedrock needs a model id (BEDROCK_MODEL_ID)."
        return None

    def chat_url(self):
        return f"{self.base}/model/{urllib.parse.quote(self.model, safe='')}/converse"

    def request_headers(self):
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def signed_headers(self, method, url, body):
        if self.api_key:
            return self.request_headers()
        return sigv4_headers(method, url, self.region, "bedrock", self.access_key, self.secret_key,
                             self.session_token, json.dumps(body).encode("utf-8"))

    def build_body(self, system_prompt, messages):
        body = {"messages": [{"role": m["role"], "content": [{"text": m["content"]}]} for m in as_messages(messages)],
                "system": [{"text": system_prompt}],
                "inferenceConfig": {"maxTokens": self.max_tokens}}
        if self.temperature is not None:
            body["inferenceConfig"]["temperature"] = self.temperature
        return body

    def parse_response(self, text):
        blocks = json.loads(text)["output"]["message"]["content"]
        return "".join(b.get("text", "") for b in blocks if isinstance(b, dict)).strip()

    def failure(self, status, body_text):
        return super().failure(status, body_text).replace("rejected the API key", "rejected the credentials")

    def status_lines(self, check=True):
        problem = self.config_problem()
        lines = [f"🔌 LLM backend: {self.label}", f"   Endpoint : {self.base or '(set AWS_REGION)'}",
                 f"   Model    : {self.model or '(not set)'}", f"   Auth     : {self.auth_mode() or 'NOT SET'}"]
        lines.append(f"❌ {problem.split(': ', 1)[-1]}" if problem else
                     "ℹ️ No live probe for Bedrock (listing models needs separate permissions); the first request validates the setup.")
        return lines

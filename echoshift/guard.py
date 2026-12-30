"""Quarantine sensitive replies before history, scoring or persistence."""

import re

from .models import ModelError, decode_escapes, sensitive

# Reject an entire observation before scoring or extending history. Redacting
# already graded fields would break M4 checksums and change the replayed grade.
_PRIVATE = re.compile(
    r"""(?ix)
    (?:api[_\s-]?key|authorization|password|passwd|secret|token|cookie|密码|密钥)
    (?:["']|\s*[:=：]) | [\w.+-]{1,64}@[\w.-]+\.[a-z]{2,} | (?<!\d)1[3-9]\d{9}(?!\d)
    | /(?:Users|home|private|tmp|var|etc|root|opt)/ | [a-z]:[\\/] | traceback\s*\(
    """
)


class GuardedModel:
    def __init__(self, adapter, paid_token=None):
        self.adapter = adapter
        self.config = adapter.config
        self.paid_token = paid_token

    def complete(self, messages):
        reply = self.adapter.complete(messages)
        for text in (reply.text, reply.refusal, reply.response_model):
            if isinstance(text, str):
                decoded = decode_escapes(text)
                if (
                    _PRIVATE.search(decoded)
                    or sensitive(decoded)
                    or (
                        self.paid_token
                        and any(
                            self.paid_token.get_secret_value() in value
                            for value in (text, decoded)
                        )
                    )
                ):
                    raise ModelError("sensitive_response")
        return reply

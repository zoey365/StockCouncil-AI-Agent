"""Session-provided credentials only. Never log keys, prompts or provider exceptions."""
from openai import OpenAI

BASE_URL = "https://api.openai-proxy.org/v1"


class ModelError(RuntimeError):
    pass


def ask_model(api_key, model_name, messages):
    if not api_key or not api_key.strip():
        raise ModelError("请先填写 API Key。")
    try:
        # No automatic retries: a failed round can resume without repeating completed calls.
        with OpenAI(api_key=api_key.strip(), base_url=BASE_URL,
                    timeout=45.0, max_retries=0) as client:
            response = client.chat.completions.create(model=model_name, messages=messages)
        text = response.choices[0].message.content
        if not isinstance(text, str) or not text.strip():
            raise ModelError("模型返回空消息，请稍后重试。")
        return text.strip()
    except ModelError:
        raise
    except Exception as error:
        name = type(error).__name__
        if name in {"AuthenticationError", "PermissionDeniedError"}:
            message = "模型服务认证或权限失败，请检查密钥与模型权限。"
        elif name == "RateLimitError":
            message = "模型服务限流或额度不足，请稍后重试或检查余额。"
        elif "Timeout" in name or "Connection" in name:
            message = "模型服务连接超时或不可用；已完成的发言会保留。"
        else:
            message = "模型服务未能完成请求，请检查模型是否可用后重试。"
        raise ModelError(message) from None

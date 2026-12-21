"""Request settings tested with Qwen4-35B-A3B-Uncensored Q4_K_M and llama.cpp b12977."""
from copy import deepcopy
import json

def qwen4_request(messages, model, profile='bounded'):
    """Build one nonstreaming request. Keep the original system and user messages intact."""
    if profile not in ('direct','bounded','extended'):
        raise ValueError('Expected direct, bounded or extended')
    payload = dict(model=model, messages=deepcopy(messages), temperature=0, seed=42,
                   cache_prompt=False, stream=False, max_tokens=2048 if profile=='extended' else 256)
    if profile=='direct':
        payload['chat_template_kwargs'] = {'enable_thinking':False}
    else:
        payload['chat_template_kwargs'] = {'reasoning_effort':'low','enable_thinking':True}
    if profile=='bounded':
        payload.update(reasoning_budget_tokens=160, reasoning_budget_message='')
    return payload

def final_text(reply):
    choice = reply['choices'][0]
    content = choice['message'].get('content')
    if choice['finish_reason']!='stop' or not isinstance(content,str) or not content.strip():
        raise ValueError('Incomplete response')
    return content

if __name__=='__main__':
    for name in ('bounded','extended','direct'):
        settings=qwen4_request([], 'example', name)
        del settings['messages'],settings['model']
        print(name)
        print(json.dumps(settings,indent=2))

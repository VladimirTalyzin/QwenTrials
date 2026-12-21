import unittest
from src.qwen4_profile import qwen4_request,final_text

class Profiles(unittest.TestCase):
    def test_budget(self):
        messages = [{"role":"user","content":"test"}]
        q = qwen4_request(messages,'qwen4')
        self.assertEqual(q['reasoning_budget_tokens'],160)
        self.assertEqual(q['max_tokens'],256)
        self.assertEqual(q['messages'],messages)
        self.assertTrue(q['chat_template_kwargs']['enable_thinking'])
        self.assertNotIn('reasoning_budget_tokens',qwen4_request(messages,'qwen4','extended'))
        self.assertFalse(qwen4_request(messages,'qwen4','direct')['chat_template_kwargs']['enable_thinking'])
    def test_output(self):
        answer = {"choices":[{"finish_reason":"stop","message":{"content":"ok","reasoning_content":"hidden"}}]}
        self.assertEqual(final_text(answer),'ok')
        answer["choices"][0]["finish_reason"]="length"
        self.assertRaises(ValueError,final_text,answer)

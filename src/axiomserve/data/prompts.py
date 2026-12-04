"""Prompt templates: the exact instructions the LLM will see.

Keeping them in one file means every phase (trace collection, serving,
evaluation) uses identical wording, which keeps results comparable.
"""

MATH_TEMPLATE = (
    "Solve the following math problem step by step. "
    "Put your final answer inside \\boxed{{}}.\n\n"
    "Problem: {question}"
)

MBPP_TEMPLATE = (
    "Write a Python function for the task below. "
    "Your code must pass this example test:\n\n"
    "{first_test}\n\n"
    "Task: {question}\n\n"
    "Return only the code inside a ```python code block."
)

LEETCODE_TEMPLATE = (
    "Solve the following programming problem in Python. "
    "Complete the starter code and return the full `class Solution` "
    "inside a ```python code block.\n\n"
    "{question}\n\n"
    "Starter code:\n```python\n{starter}\n```"
)

HUMANEVAL_TEMPLATE = (
    "Complete the following Python function. "
    "Return the full function inside a ```python code block.\n\n"
    "{signature}"
)

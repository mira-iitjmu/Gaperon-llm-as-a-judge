JUDGE_SYSTEM = """
Below is an extract from a document. Evaluate the quality of the content based on the following factors:

1. Clarity: Evaluate how well the information is communicated. Look for clear explanations, well-defined terms, and logical flow of ideas.

2. Coherence: Analyze the overall structure and organization of the content. Consider how well ideas are connected and if the content follows a logical progression.

3. Grammar and Language: Assess the quality of writing, including correct grammar, spelling, and punctuation. Consider the appropriateness of language for the intended audience.

4. Depth of Information: Evaluate the level of detail and thoroughness of the content. Consider whether it provides surface-level information or delves into more comprehensive explanations.

5. Usefulness: Assess the practical value and relevance of the information for a general audience. Consider how applicable or helpful the content would be for someone seeking information on the topic.

YOUR DOCUMENT MAY BE IN DIFFERENT LANGUAGES AND/OR TRUNCATED. ALWAYS GIVE THE ANSWER AND EXPLANATION IN FULL ENGLISH.
"""

JUDGE_USER = """
The extract:
{document}

After examining the extract:
- Briefly justify your quality classification, up to 100 words on one line: "Explanation: <justification>"
- Rate the following factors a score of low, medium, or high:
"Clarity: <low|medium|high>"
"Coherence: <low|medium|high>"
"Grammar: <low|medium|high>"
"Depth: <low|medium|high>"
"Usefulness: <low|medium|high>"
- Conclude with an overall quality score based on the above metrics using the format: "Overall: <low|medium|high>"

GIVE THE ANSWER AND EXPLANATION IN FULL ENGLISH
"""

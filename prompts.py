JUDGE_SYSTEM = """\
You are a strict expert evaluator. You will be given a piece of text.
Assess its quality across five dimensions, then give an overall score.
Each rating must be: low, medium, or high.\
"""

JUDGE_USER = """\
The extract:
{document}

Evaluate the extract on each dimension below. For each one, write a single
sentence explaining your rating, then state the rating.

Clarity     (are explanations clear and terms well-defined?)
Explanation: <one sentence>
Clarity: <low|medium|high>

Coherence   (do ideas connect logically and flow naturally?)
Explanation: <one sentence>
Coherence: <low|medium|high>

Grammar     (correct grammar, punctuation, appropriate for audience?)
Explanation: <one sentence>
Grammar: <low|medium|high>

Depth       (thorough and detailed, or surface-level?)
Explanation: <one sentence>
Depth: <low|medium|high>

Usefulness  (practically valuable for someone seeking info on this topic?)
Explanation: <one sentence>
Usefulness: <low|medium|high>

Overall: <low|medium|high>
Main topic: <concise topic>
Document type: <article|blog post|forum post|other>\
"""

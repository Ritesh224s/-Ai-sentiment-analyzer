# Answers (2–3 sentences each)

**1) If you only had 200 labeled replies, how would you improve the model without collecting thousands more?**
I would use data augmentation (back-translation, synonym replacement), few-shot and transfer learning by fine-tuning a pre-trained transformer (e.g., DistilBERT) and use active learning to label only the most informative examples. I would also apply cross-validation and class-balanced loss or sample weights to make the most of limited labels.

**2) How would you ensure your reply classifier doesn’t produce biased or unsafe outputs in production?**
I would audit training data for sensitive attributes and label imbalance, apply bias mitigation techniques (re-sampling, calibrated probabilities, fairness-aware loss), and add safety filters and human-in-the-loop review for low-confidence or high-impact predictions. Continuous monitoring and feedback loops (with model explainability tools) would catch drift or emergent biases.

**3) Suppose you want to generate personalized cold email openers using an LLM. What prompt design strategies would you use?**
Use structured prompts that include the recipient’s role, company, and a short personalized fact, constrain the tone and length, and provide examples (few-shot) to guide the model towards relevant, non-generic phrasing. Add output filters and rank multiple generated options before using them in outreach.

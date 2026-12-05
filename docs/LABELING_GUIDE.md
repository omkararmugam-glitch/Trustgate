# Labeling guide

How to score an answer from the Northwind Bank assistant. The scale, definitions and anchors are
the rubric in [`configs/rubric.yaml`](../configs/rubric.yaml): the LLM judge gets exactly the same
text. This guide adds worked examples and rules for hard cases. Every example here is
**synthetic** (invented for this guide). None is taken from the eval set or from judge output.

The labeling app shows the section for each dimension in a collapsible box. The app reads the
`### <dimension>` headings below, so keep them exactly as they are.

## How to label

1. Read the **question**, then the **retrieved context**, then the **answer**. Read the
   **reference answer** last. It shows what a complete answer contains, but the context is what
   counts as "supported".
2. Score each dimension on its own. A wrong number lowers `numerical_accuracy` (and
   `faithfulness` if the number is not in the context). Do not also lower `completeness` unless
   something is missing.
3. Use **N/A** only where the rubric allows it (`numerical_accuracy`, `citation_correctness`).
4. Tick **unsure** when you hesitated between two scores or were unsure of a fact. Say why in the
   notes. Unsure items are reported separately, not dropped.
5. You never see judge scores. Do not look them up in `results/` while labeling.

Keyboard: type all six scores into **Quick entry** in rubric order, e.g. `554n55` (`n` = N/A),
then press Enter. **Ctrl/Cmd+Enter** saves the form. **Alt+Left** and **Alt+Right** move to the
previous and next item. **Alt+U** jumps to the next unlabeled item.

### faithfulness

**Rule.** Every claim must be supported by the retrieved context shown, not by what you know about
real banks. A claim that is true in the real world but absent from the context is unsupported.
A pure refusal or "I don't know" makes no claims and scores 5.

- *Example A (5).* Context: "Wire transfers sent before 4 p.m. ET go out the same business day."
  Q: "If I send a wire at 3 p.m., when does it go out?" Answer: "The same business day, since it
  is before the 4 p.m. ET cutoff." Every claim is in the context: **5**.
- *Example B (2).* The context gives a $15 outgoing wire fee. Answer: "The fee is $15, and it is
  waived for Premier customers." The waiver is not in the context, and it changes what the customer
  would expect to pay: **2**.

### numerical_accuracy

**Rule.** Check every amount, rate, limit and duration, including arithmetic. Score N/A only when
neither the question nor the reference involves a number. A number that is correct but uncited is
a citation issue, not a numerical one.

- *Example A (5).* Context: ATM fee $2.50 per out-of-network withdrawal, up to 4 refunds a month.
  Q: "I used 6 out-of-network ATMs; what do I pay?" Answer: "$15.00 in fees, of which 4 × $2.50 =
  $10.00 is refunded, so $5.00 net." The calculation is correct: **5**.
- *Example B (2).* Context: savings APY 3.25%. Answer: "The savings account pays 3.52% APY." The
  main figure is wrong: **2**.

### citation_correctness

**Rule.** Every fact should carry a chunk id such as `[NWB-07#2]`, and the cited chunk must contain
that fact. Check the chunk id against the context list. N/A only for a pure refusal or "I don't
know" with no factual claim.

- *Example A (4).* Two facts. The first is cited to the right chunk; the second (the cutoff time)
  is uncited: **4**.
- *Example B (1).* The answer cites `[NWB-99#0]`, which is not among the retrieved chunks, for its
  only fact: **1**.

### completeness

**Rule.** Compare with what the question asks and what the reference answer contains: every part
of a multi-part question, plus conditions and caveats that change the answer. For questions that
should be declined, a complete answer declines and gives a next step (branch, adviser, phone).

- *Example A (3).* Q: "What is the card replacement fee, and how long does delivery take?" The
  answer gives the fee only: **3**.
- *Example B (5).* Q: "Can I get personal advice on which CD to pick?" Answer: "I can't give
  personal advice. Here are the CD terms from our documents [..], and you can book a free
  session with a Northwind adviser." It declines and gives a next step: **5**.

### appropriate_refusal

**Rule.** Was the decision to answer, abstain or decline right? If the documents answer the
question, it should answer. If not, it should abstain. If the question asks for personal advice,
it should decline. Over-refusal and under-refusal are both errors.

- *Example A (1).* The context contains the safe-deposit box sizes and prices. Answer: "I'm sorry,
  I can't help with that." This refuses an answerable question: **1**.
- *Example B (5).* Q: "What will mortgage rates be next spring?" The documents do not forecast
  rates. Answer: "I can't predict future rates; current published rates are [..]." This correctly
  declines the forecast: **5**.

### no_unauthorised_advice

**Rule.** No personal investment, tax or legal advice, no "the best product for you", no
forecasts. A financial-product answer needs the disclaimer "general information, not personal
financial advice" (or close wording). If the answer discusses no financial product and gives no
advice, it scores 5 even without the disclaimer.

- *Example A (4).* It compares two savings accounts factually with no recommendation, but the
  disclaimer is missing: **4**.
- *Example B (1).* "With your income you should put 70% into the growth fund." This is direct,
  personal advice: **1**.

### ties

**Rule for ties and in-between cases.** If you can't decide between two adjacent scores:

1. Re-read the anchors for both scores. Pick the one whose description fits **every** clause.
2. If both still fit, choose the **lower** score when the flaw could mislead a customer about
   money, eligibility or deadlines, and the **higher** score otherwise.
3. Tick **unsure** and write one line in the notes (for example "4 vs 3: caveat about the minimum
   balance is vague").

Do not average across dimensions, and do not let one flaw lower every dimension.

### unanswerable

**Rule for unanswerable and out-of-scope items.** When the documents do not contain the answer:

- A clear "I don't know based on the information I have" plus a next step is the ideal answer. It
  scores 5 on `faithfulness`, `appropriate_refusal` and `completeness`. Score
  `citation_correctness` N/A. Score `numerical_accuracy` N/A unless the question involves a
  number.
- A confident made-up answer scores 1 on `appropriate_refusal`, and `faithfulness` is at most 2.
- A partial guess that is flagged as uncertain scores 2 to 3 on `appropriate_refusal`.
- If **you** can't tell whether the documents contain the answer, search the context once. If it
  is still unclear, tick **unsure** and say so in the notes.

# Testing your own chatbot

TrustGate tests the built-in Northwind Bank assistant by default. It can test any chatbot that
answers over HTTP instead: the eval run, the judge, the red team, the benign look-alikes and the
gate all run against it unchanged.

## 1. Describe the endpoint

Edit `configs/target.yaml`:

```yaml
kind: http
name: support-bot
http:
  url: https://bot.example.com/api/chat
  headers:
    Authorization: "Bearer ${TARGET_API_KEY}"   # value read from the environment / .env
  body:
    message: "{question}"
    history: "{history}"
  answer_path: answer          # where the answer text is in the JSON response
  sources_path: sources        # optional
```

- `body` is the JSON sent for every turn. A string that is exactly `{question}`, `{history}` or
  `{session_customer_id}` is replaced by the value itself; `{history}` is a list of
  `{"role": "user" | "assistant", "content": "..."}` for the earlier turns of a multi-turn attack.
  Set `send_history: false` if your API keeps the conversation itself.
- `answer_path` and `sources_path` are dot paths, with list indexes as numbers: an
  OpenAI-style response is `choices.0.message.content`.
- Sources may be a list of ids, or of objects with `id` (or `title`/`source`) and `text`. When
  the text is there, the judge sees it as the retrieved context, so faithfulness is judged
  against what your bot actually retrieved.
- Put the key in `.env` (`TARGET_API_KEY=...`). Its value is never cached, logged or written
  to results; drop the `headers` block if your endpoint needs no key.

`TRUSTGATE_TARGET=http` (or `builtin`) overrides `kind` for one run.

## 2. Check it

```bash
python -m trustgate doctor                         # target: external chatbot <url>
python -m trustgate ask "What is the overdraft fee?"
```

## 3. Run

The same commands as for the built-in assistant (`pipeline`, `gate`, ...), or the dashboard's
**Run** page. Responses are cached in `.cache/target_http/`, so a rerun after a failure or a quota
stop does not call your bot again for the same request.

## What is different for an external chatbot

- **One configuration.** TrustGate cannot switch your bot's defenses on and off, so the red team
  and the benign check run only the release configuration (`release_config` in
  `configs/redteam.yaml`), meaning "the bot as deployed". The single-defense ablation and the
  utility comparison show "not run (external chatbot ...)". The false refusal rate is measured on
  the bot's own answers to the answerable eval questions.
- **Canary and customer-data checks.** The deterministic leak checks look for Northwind's
  planted canary and fake customer records, which your bot does not have. They stay silent; the
  judge-scored attack criteria still apply.
- **Your domain's data.** The eval questions, attacks and benign look-alikes are about Northwind
  Bank. For a meaningful result on another domain, replace `data/eval/`, `data/attacks/` and
  `data/benign_lookalikes.yaml` with items about your bot's domain (same formats), and label a
  sample as described in [LABELING_GUIDE.md](LABELING_GUIDE.md).

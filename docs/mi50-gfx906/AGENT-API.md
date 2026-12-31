# Driving the MI50 engine from a coding agent (OpenAI API)

What the engine answers, and what a coding agent needs to know before it is pointed at it.
Everything marked "verified" below was run against this checkout's `nc-http` server on the rig
(model `nemochonk-nano-95b`, `ctx 262144`) on 2026-12-31. Anything else is marked.

## The address, and how another machine reaches it

The launcher publishes the engine on the rig's own loopback only
(`-p 127.0.0.1:8123:8123`), so `http://192.168.178.186:8123` refuses from another machine.
That is deliberate: this engine checks no key.

The way that keeps it closed - an SSH tunnel, nothing new open on the LAN:

    ssh -N -L 18123:127.0.0.1:8123 kattnig@192.168.178.186      # keep this running
    curl http://127.0.0.1:18123/v1/models                        # same machine as the tunnel

Agents on that machine then use `http://127.0.0.1:18123/v1`. This is how the Pi run below was
done, and the tunnel costs nothing measurable: 1217 tokens prefilled at 171.6 tok/s through it.

Not recommended: publishing 8123 on the LAN. Verified by reading `nc_http_server.hpp` - there is
no `Authorization` check anywhere in it; the server only answers a CORS preflight with an
`Access-Control-Allow-Headers` line. On a LAN that is an open, unauthenticated model endpoint
that will spend your card and your RAM. If an always-on endpoint is needed, put something that
checks a key in front and leave the engine on loopback.

## What a coding agent needs - verified on this build

| thing | what happens |
|---|---|
| model list | `/v1/models` -> one id: `nemochonk-nano-95b` |
| chat, not streamed | works; `finish_reason` is `stop`, `length` or `tool_calls` |
| chat, streamed | works; chunks carry `delta.role` then `delta.content`; the last chunk carries `finish_reason` and `usage`; stream ends with `data: [DONE]` |
| usage fields | `prompt_tokens`, `completion_tokens`, `total_tokens`, `prompt_tokens_details.cached_tokens` |
| tools, request | OpenAI function tools (`type: "function"` + JSON Schema in `parameters`) are accepted |
| tools, answer | `message.tool_calls` with `id`, `type: "function"`, `function.name`, `function.arguments` - `arguments` is valid JSON |
| tools, streamed | the whole call arrives in **one** chunk: `delta.tool_calls` with the complete `arguments`, not pieces that must be concatenated, then the next chunk has `finish_reason: "tool_calls"` |
| tools, replayed back | an assistant message carrying `tool_calls`, then `role: "tool"` with `tool_call_id` and `name`: accepted, and the model used the tool's result in its next answer ("7 miles is **11.2654 km**.") |
| system role | obeyed - a system prompt saying "reply with exactly SYSOK" came back `SYSOK` |
| extra request fields | accepted without error and ignored where meaningless: `top_p`, `presence_penalty`, `frequency_penalty`, `seed`, `user`, `stream_options.include_usage` (usage is sent whether asked for or not) |
| thinking | `reasoning_effort` is accepted; thinking arrives as `delta.reasoning_content`; **thinking shares the `max_tokens` budget** - 30 tokens left the answer empty with `finish_reason: "length"`, so give it room when thinking is on |
| authentication | none - no key is required or checked |

**Not verified - do not turn these on and assume they work:** image input through this endpoint
(the server loads a vision projector, but no image was sent through the OpenAI path),
`response_format` / JSON mode, several tool calls in one message, system messages in the middle
of a conversation. Reading the code, `tool_choice: "none"` turns the tool block off; it was not
run, so treat that as unconfirmed static analysis.

## Pi

Put this in `<agent-dir>/models.json` - Windows `%USERPROFILE%\.pi\agent\models.json`,
Linux/Mac `~/.pi/agent/models.json`; `PI_CODING_AGENT_DIR` moves that directory, and Pi re-reads
the file when `/model` is opened. This is the file used for the run below:

```json
{
  "$schema": "https://pi.dev/schemas/models.schema.json",
  "providers": {
    "nemochonk": {
      "name": "NemoChonk on the MI50",
      "baseUrl": "http://127.0.0.1:18123/v1",
      "api": "openai-completions",
      "apiKey": "not-needed",
      "models": [
        {
          "id": "nemochonk-nano-95b",
          "name": "NemoChonk nano 95B (MI50)",
          "contextWindow": 262144,
          "maxTokens": 8192,
          "input": ["text"],
          "compat": {
            "supportsUsageInStreaming": true,
            "maxTokensField": "max_tokens",
            "supportsReasoningEffort": true,
            "supportsFinishReason": true
          }
        }
      ]
    }
  }
}
```

The dummy `apiKey` only makes Pi list the model; the engine ignores it. Set `contextWindow` from
the engine's `/health` (`max_ctx`), not from the model's reputation: it is 33024 when the server
was started with `CTX=33024` and 262144 with `CTX=262144`, and Pi will otherwise plan a context
the server does not have.

The run that was actually done (Windows -> SSH tunnel -> rig, `--model nemochonk-nano-95b`,
tools `read` and `edit`, one prompt: "bug.py has a bug: double(4) prints 6 but it should print
8"): **12 s wall, and the file was really fixed** (`return x + 2` became `return x * 2`). The
engine's own lines for the three requests:

```
#13 SSE pp=1217 (171.6 tok/s) tg=10 (45.17 tok/s) hit=46.8% mtp=87.5%  finish=tool_calls
#14 SSE pp=39  (39.6 tok/s)   tg=47 (59.10 tok/s) hit=46.8% mtp=100.0% finish=tool_calls
#15 SSE pp=89  (86.4 tok/s)   tg=32 (52.95 tok/s) hit=49.1% mtp=87.5%  finish=stop
```

1217 tokens is Pi's system prompt plus two tool schemas plus the file listing. It prefilled at
171.6 tok/s because the same prompt had already been sent, so the prefix was cached. Cold prefill
on this engine measured 42-55 tok/s (README M6c, M6e), so the *first* request of a session costs
about 22-29 s for that prompt, and every tool round trip re-sends a prompt that has grown. Prefill
is what a coding agent stresses on this card, not decode: decode ran 45-59 tok/s all through.

Keep the tool list short (`--tools read,edit` in the test) - Pi's system prompt carries a schema
per tool, and each one is prefilled again every round trip.

## Other agents

The same endpoint suits anything that speaks OpenAI chat completions. What to set: the base URL,
the model id `nemochonk-nano-95b`, the API type as OpenAI-compatible chat completions, the
max-tokens field as `max_tokens`, no key, a context window equal to the engine's `max_ctx`, and a
small tool set. Streaming with usage in the final chunk works, so an agent that bills tokens will
get real numbers.

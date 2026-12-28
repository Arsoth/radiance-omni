/* universal_zero_thinking_test.cpp -- OMNI-ONLY (DO NOT UPSTREAM):
 * Omni-Only: true (do not upstream)
 *
 * Comprehensive CPU-only unit tests for native, universal True Zero-Thinking
 * (`enable_thinking: false` / `reasoning_effort: "none" | "off" | "minimal"` /
 * `thinking: {"type": "disabled"}` / `reasoning: {"enabled": false}`) across:
 *   1. Muse Glimmer 1.5 (ATEM): low-effort fallback + closed `to=self` suffix, idempotency,
 *      ATEM parser (chat + tool calls + streaming), ThinkLoopGuard + CAST think_exit,
 *      structured outputs / tool_choice=required / /tokenize / Anthropic / Responses.
 *   2. NemoChonk (Mistral Tekken v15 `[THINK]`/`[/THINK]`): `{"reasoning_effort": "low"}` +
 *      `[THINK][/THINK]` suffix after `[/INST]` and `[/TOOL_RESULTS]`, idempotency,
 *      Mistral parser (chat + `[TOOL_CALLS]` + streaming), ThinkLoopGuard, structured outputs.
 *   3. Zero impact / bit-identical parity on Qwen4, Qwen3.8, Gemma-4, GPT-OSS Harmony,
 *      Inkling 2 ladder, and non-reasoning models (Llama-2/Mistral-7B `[/INST]` and ChatML).
 */
#include "rad_test.h"

#include "../arch/common/rad_gemma4_chat.h"
#include "../arch/mistrallarge5/chat.h"
#include "../arch/museglimmer/rad_museglimmer_chat.h"
#include "cvec.h"
#include "sample/grammar.h"
#include "server/bridges.h"
#include "server/oai.h"
#include "server/server.h"
#include "server_fakes.h"
#include "text/chat.h"
#include "text/chatfmt.h"
#include "text/chatparse.h"
#include "text/token_view.h"
#include "tokenizer_fixture.h"
#include "util/json.h"

#ifdef RAD_OMNI_ONLY
#include "think_loop_guard.h"
#endif

#include <algorithm>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace rad;
using namespace rad::server;
using json = Json;

namespace {

/* Faithful stock Muse Glimmer 1.5 ATEM template: does NOT read `enable_thinking`, accepts
 * `reasoning_effort` in {low, medium, high, xhigh} (default xhigh), ends in `<|start|>assistant`. */
const char* kStockMuse15Jinja =
    "{%- set tools = tools | default(none) -%}\n"
    "{%- set add_generation_prompt = add_generation_prompt | default(false) -%}\n"
    "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}\n"
    "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}\n"
    "{%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}\n"
    "    {{- raise_exception('Unsupported reasoning_effort: ' ~ reasoning_effort ~ '. Expected one of: low, medium, high, xhigh.') -}}\n"
    "{%- endif -%}\n"
    "{{- bos_token -}}\n"
    "{{- '<|start|>system<|message|>' -}}\n"
    "{%- if tools -%}{{- 'Tools: ' ~ (tools | tojson) ~ '\n\n' -}}{%- endif -%}\n"
    "{{- 'Reasoning strength: ' ~ reasoning_effort_map[reasoning_effort] ~ '.<|eot|>' -}}\n"
    "{%- for message in messages -%}\n"
    "    {%- if message['role'] == 'user' -%}\n"
    "        {{- '<|start|>user<|message|>' ~ message['content'] ~ '<|eot|>' -}}\n"
    "    {%- elif message['role'] == 'tool' -%}\n"
    "        {{- '<|start|>tool ' ~ (message.get('name') or 'fn') ~ '<|message|>' ~ (message.get('content') or '') ~ '<|eot|>' -}}\n"
    "    {%- elif message['role'] == 'assistant' -%}\n"
    "        {%- set r = message.get('reasoning_content') or message.get('reasoning') -%}\n"
    "        {%- if r -%}{{- '<|start|>assistant to=self<|message|>' ~ r ~ '<|eom|>' -}}{%- endif -%}\n"
    "        {%- if message.get('tool_calls') -%}\n"
    "            {%- for tc in message['tool_calls'] -%}\n"
    "                {{- '<|start|>assistant to=' ~ tc.function.name ~ '<|message|><atem:function_calls><atem:invoke name=\"' ~ tc.function.name ~ '\"></atem:invoke></atem:function_calls><|eot|>' -}}\n"
    "            {%- endfor -%}\n"
    "        {%- else -%}\n"
    "            {{- '<|start|>assistant to=user<|message|>' ~ (message.get('content') or '') ~ '<|eot|>' -}}\n"
    "        {%- endif -%}\n"
    "    {%- endif -%}\n"
    "{%- endfor -%}\n"
    "{%- if add_generation_prompt -%}\n"
    "    {{- '<|start|>assistant' -}}\n"
    "{%- endif -%}";

#ifdef RAD_OMNI_ONLY
std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

/* Custom `--override-chat-template` Muse 1.5 template that already implements `_no_think`
 * (verifies 100% idempotency: no duplicate ` to=self<|message|><|eom|><|start|>assistant`). */
const char* kOverrideMuse15Jinja =
    "{%- set add_generation_prompt = add_generation_prompt | default(false) -%}\n"
    "{%- set _no_think = (enable_thinking is defined and enable_thinking is false) -%}\n"
    "{%- set reasoning_effort = reasoning_effort | default('low' if _no_think else 'xhigh', true) -%}\n"
    "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}\n"
    "{%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}\n"
    "    {{- raise_exception('Unsupported reasoning_effort: ' ~ reasoning_effort) -}}\n"
    "{%- endif -%}\n"
    "{{- bos_token -}}\n"
    "{{- '<|start|>system<|message|>Reasoning strength: ' ~ reasoning_effort_map[reasoning_effort] ~ '.<|eot|>' -}}\n"
    "{%- for message in messages -%}\n"
    "    {%- if message['role'] == 'user' -%}\n"
    "        {{- '<|start|>user<|message|>' ~ message['content'] ~ '<|eot|>' -}}\n"
    "    {%- elif message['role'] == 'assistant' -%}\n"
    "        {{- '<|start|>assistant to=user<|message|>' ~ (message.get('content') or '') ~ '<|eot|>' -}}\n"
    "    {%- endif -%}\n"
    "{%- endfor -%}\n"
    "{%- if add_generation_prompt -%}\n"
    "    {%- if _no_think -%}\n"
    "        {{- '<|start|>assistant to=self<|message|><|eom|><|start|>assistant' -}}\n"
    "    {%- else -%}\n"
    "        {{- '<|start|>assistant' -}}\n"
    "    {%- endif -%}\n"
    "{%- endif -%}";
#endif

/* Lightweight IScheduler that emits pre-tokenized `reply_tokens` verbatim into each request's Sink
 * so HTTP endpoint tests run against real TokenizerBridge + ChatTemplateBridge. */
struct TokenScheduler final : IScheduler {
    std::vector<int32_t> reply_tokens;
    std::mutex           mu;
    std::vector<Request> seen;
    std::vector<std::thread> workers;
    std::atomic<uint64_t> next_id{1};

    ~TokenScheduler() override {
        std::vector<std::thread> ws;
        { std::lock_guard<std::mutex> lk(mu); ws.swap(workers); }
        for (auto& t : ws) if (t.joinable()) t.join();
    }

    uint64_t submit(Request&& r) override {
        const uint64_t id = next_id.fetch_add(1);
        void* sink = r.sink;
        const int32_t cap = r.max_tokens;
        std::vector<int32_t> toks;
        {
            std::lock_guard<std::mutex> lk(mu);
            seen.push_back(r);
            toks = reply_tokens;
            workers.emplace_back([sink, cap, toks] {
                sink_admitted(sink);
                int32_t n = 0;
                for (int32_t t : toks) {
                    if (n >= cap) break;
                    if (sink_cancelled(sink)) { sink_finish(sink, Finish::Cancelled); return; }
                    if (!sink_push(sink, t, nullptr)) return;
                    ++n;
                }
                sink_finish(sink, n >= cap ? Finish::Length : Finish::Stop);
            });
        }
        return id;
    }
    void cancel(uint64_t) override {}
    void reap(uint64_t) override {}
    rad::server::SchedMetrics metrics() const override { return {}; }
};

/* Real in-memory byte-level BPE vocab + TokenizerBridge + ChatTemplateBridge + GrammarBridge +
 * Server harness for CPU-only end-to-end verification. */
struct RealChatEnv {
    std::shared_ptr<const Vocab>        vocab;
    std::unique_ptr<TokenizerBridge>    tok;
    std::unique_ptr<ChatTemplateBridge> chat;
    std::unique_ptr<GrammarBridge>      gram;
    TokenView                           vview;
    TokenScheduler                      sched;
    std::unique_ptr<Server>             srv;

    bool init(const std::string& jinja,
              const std::string& bos_str,
              const std::string& eos_str,
              const std::vector<std::string>& extra_specials,
              const RadChatFormat* declared_fmt = nullptr,
              const std::string& plugin_name = "",
              const ServerOptions& srv_opts = ServerOptions{}) {
        const std::string corpus =
            "assistant user system tool to=self to=user to=call to=commentary to=calculate_area "
            "Reasoning strength: 8. 32. 256. 512. Hello world! 391 Paris get_weather ping "
            "calculate_area base height city days json true false null";
        VocabBuild vb = tokfix::train_bytelevel(corpus, tokfix::k_gpt2, 64);
        vb.steps = { tokfix::split_step(tokfix::k_gpt2),
                     tokfix::bytelevel_step(),
                     tokfix::simple_step(RAD_DEC_BYTELEVEL) };

        std::vector<std::pair<std::string, uint8_t>> specials;
        auto add_unique = [&](const std::string& s) {
            if (s.empty()) return;
            for (const auto& kv : specials)
                if (kv.first == s) return;
            specials.push_back({ s, (uint8_t)RAD_TT_CONTROL });
        };
        add_unique(bos_str);
        add_unique(eos_str);
        for (const auto& sp : extra_specials) add_unique(sp);

        const int32_t base_id = (int32_t)vb.tokens.size();
        tokfix::add_specials(vb, specials);
        auto find_sp = [&](const std::string& s) -> int32_t {
            for (size_t i = 0; i < specials.size(); ++i)
                if (specials[i].first == s) return base_id + (int32_t)i;
            return -1;
        };
        vb.bos = find_sp(bos_str);
        vb.eos = find_sp(eos_str);
        vb.add_bos = false;
        vb.add_eos = false;
        vb.chat_template = jinja;

        vocab = tokfix::load(std::move(vb));
        if (!vocab) return false;
        tok = std::make_unique<TokenizerBridge>(vocab);
        chat = std::make_unique<ChatTemplateBridge>();
        if (chat->init(*vocab, declared_fmt, plugin_name) < 0 || !chat->ready()) return false;
        if (vview.init(vocab) < 0) return false;
        gram = std::make_unique<GrammarBridge>(&vview);

        Deps d;
        d.sched   = &sched;
        d.tok     = tok.get();
        d.chat    = chat.get();
        d.grammar = gram.get();
        ServerOptions o = srv_opts;
        o.model_id = "test-model";
        o.max_ctx  = 8192;
        srv = std::make_unique<Server>(d, o);
        srv->probe_reasoning_efforts();
        return true;
    }

    OaiDeps odeps() const {
        OaiDeps d;
        d.tok     = tok.get();
        d.chat    = chat.get();
        d.grammar = gram.get();
        return d;
    }

    OaiLimits limits() const {
        OaiLimits l;
        l.model_id = "test-model";
        l.max_ctx  = 8192;
        l.template_off_efforts = srv->template_off_efforts();
#ifdef RAD_OMNI_ONLY
        l.template_nothink_needs_low_effort = srv->template_nothink_needs_low_effort();
#endif
        return l;
    }

    int parse(const std::string& body, OaiRequest* out, ApiError* err,
              const OaiLimits* lim_override = nullptr) const {
        OaiLimits l = lim_override ? *lim_override : limits();
        return parse_chat_request(body, odeps(), l, out, err);
    }

    HttpResponse post(const std::string& path, const std::string& body) {
        return srv->router().call("POST", path, body);
    }
};

#ifdef RAD_OMNI_ONLY
json sample_tools() {
    return json::parse(R"([
      {"type":"function","function":{
        "name":"calculate_area",
        "description":"Calculate triangle area.",
        "parameters":{"type":"object","properties":{
          "base":{"type":"integer"},"height":{"type":"integer"}},
          "required":["base","height"]}}},
      {"type":"function","function":{
        "name":"get_weather",
        "description":"Get weather for a city.",
        "parameters":{"type":"object","properties":{
          "city":{"type":"string"}},"required":["city"]}}}
    ])");
}

/* Stream `reply` 1 byte at a time through `IReplyParser` and assert delta concatenation matches
 * the finished `ParsedMessage` identically, with zero Reasoning deltas when `expect_no_reasoning`. */
ParsedMessage stream_1b_and_verify(const IReplyParser& parser, std::string_view reply,
                                   bool expect_no_reasoning) {
    auto r = parser.open();
    std::string rs, cs;
    std::vector<std::pair<std::string, std::string>> calls;
    std::vector<ReplyDelta> ds;
    auto collect = [&] {
        for (const ReplyDelta& d : ds) {
            if (d.kind == ReplyDelta::Reasoning) {
                if (expect_no_reasoning) CHECK(d.text.empty());
                rs += d.text;
            } else if (d.kind == ReplyDelta::Content) {
                cs += d.text;
            } else if (d.kind == ReplyDelta::CallBegin) {
                calls.push_back({ d.text, "" });
            } else if (d.kind == ReplyDelta::CallArgs) {
                CHECK(d.call < calls.size());
                if (d.call < calls.size()) calls[d.call].second += d.text;
            }
        }
        ds.clear();
    };
    for (size_t i = 0; i < reply.size(); ++i) {
        r->feed(reply.substr(i, 1), &ds);
        collect();
    }
    r->finish(&ds);
    collect();
    const ParsedMessage m = r->message();
    CHECK_EQ(rs, m.reasoning);
    CHECK_EQ(cs, m.content);
    CHECK_EQ(calls.size(), m.tool_calls.size());
    for (size_t i = 0; i < std::min(calls.size(), m.tool_calls.size()); ++i) {
        CHECK_EQ(calls[i].first, m.tool_calls[i].name);
        CHECK_EQ(calls[i].second, m.tool_calls[i].arguments);
    }
    return m;
}

CastMuseChannelInfo build_muse_channel_info(const Vocab& v) {
    CastMuseChannelInfo info;
    info.start_tok = v.find("<|start|>");
    info.msg_tok   = v.find("<|message|>");
    info.eom_tok   = v.find("<|eom|>");
    info.eot_tok   = v.find("<|eot|>");
    static constexpr std::string_view kCanon = "assistant to=self";
    Tokenizer tok;
    tok.init(std::shared_ptr<const Vocab>(&v, [](const Vocab*) {}));
    for (int32_t id = 0; id < v.n_tokens(); ++id) {
        if (v.type(id) != RAD_TT_NORMAL) continue;
        const std::string piece = tok.decode({ id }, /*render_special=*/false);
        if (piece.empty()) continue;
        bool all_ws = true;
        for (unsigned char c : piece) {
            if (c != ' ' && c != '\t' && c != '\r' && c != '\n') { all_ws = false; break; }
        }
        if (all_ws || kCanon.find(piece) != std::string_view::npos)
            info.header_pieces.emplace(id, piece);
    }
    return info;
}

/* Execution-level grammar verification: advance every token of `reply_text` through `gb` and
 * verify the grammar both admits the whole sequence and reaches `complete()`. */
void check_grammar_accepts_reply(const RealChatEnv& env, const OaiRequest& r,
                                 const std::string& reply_text) {
    GrammarSpec spec;
    spec.kind    = GrammarKind::Gbnf;
    spec.text    = r.sp.grammar;
    spec.program = r.sp.grammar_program;
    spec.lazy    = r.sp.grammar_lazy;
    spec.prefix  = r.sp.grammar_lazy ? std::string() : r.sp.grammar_prefix;
    std::unique_ptr<GrammarBackend> gb;
    std::string gerr;
    CHECK_EQ(grammar_create(spec, env.vview, &gb, &gerr), RAD_OK);
    if (!gb) return;
    const std::vector<int32_t> toks =
        env.tok->encode(reply_text, /*add_special=*/false, /*parse_special=*/true);
    CHECK(!toks.empty());
    for (int32_t t : toks) CHECK_EQ(gb->accept_token(t), RAD_OK);
    CHECK(gb->complete());
}
#endif

}  /* namespace */

#ifdef RAD_OMNI_ONLY

/* ================================================================== 1. Muse Glimmer 1.5 (ATEM) */

TEST(muse15_universal_zero_thinking_all_off_spellings_and_normal_efforts) {
    RealChatEnv env;
    REQUIRE(env.init(kStockMuse15Jinja, "<|begin_of_text|>", "<|eot|>",
                     { "<|start|>", "<|message|>", "<|eom|>", "<|eot|>" },
                     museglimmer::muse_chat_format(), "museglimmer"));

    CHECK(env.srv->template_off_efforts().empty());
    CHECK(env.srv->template_nothink_needs_low_effort());
    CHECK_EQ(env.srv->template_default_effort(), std::string("xhigh"));

    static constexpr const char* kClosedAtem =
        "<|start|>assistant to=self<|message|><|eom|><|start|>assistant";

    /* Every "thinking OFF" spelling renders Reasoning strength: 8. (low) + closed to=self block,
     * while preserving caller's resolved `reasoning_effort` (never mutating it to "low"). */
    struct OffCase {
        const char* extra;
        const char* want_effort;
        bool        want_explicit;
    };
    const OffCase off_cases[] = {
        { R"("enable_thinking":false)",                          "",        false },
        { R"("chat_template_kwargs":{"enable_thinking":false})", "",        false },
        { R"("reasoning_effort":"none")",                        "none",    true  },
        { R"("reasoning_effort":"off")",                         "none",    true  },
        { R"("reasoning_effort":"minimal")",                     "minimal", true  },
        { R"("thinking":{"type":"disabled"})",                   "",        false },
        { R"("reasoning":{"enabled":false})",                    "",        false },
        { R"("reasoning":{"effort":"none"})",                    "none",    true  },
        { R"("reasoning":{"effort":"off"})",                     "none",    true  },
        { R"("reasoning":{"effort":"minimal"})",                 "minimal", true  },
    };
    for (const OffCase& tc : off_cases) {
        OaiRequest r;
        ApiError e;
        const std::string body =
            std::string(R"({"messages":[{"role":"user","content":"17*23?"}],)") + tc.extra + "}";
        REQUIRE_EQ(env.parse(body, &r, &e), RAD_OK);
        REQUIRE_EQ(r.prompts.size(), 1u);
        const std::string& p = r.prompts[0].text;
        CHECK(has(p, "Reasoning strength: 8."));
        CHECK(!has(p, "Reasoning strength: 512."));
        CHECK(p.ends_with(kClosedAtem));
        CHECK_EQ(r.reasoning_effort, std::string(tc.want_effort));
        CHECK_EQ(r.reasoning_effort_explicit, tc.want_explicit);
        /* history_end lands right after user `<|eot|>` (before the entire assistant+closed-self). */
        CHECK(r.prompts[0].history_end > 0);
        const std::vector<int32_t> hist_toks(r.prompts[0].tokens.begin(),
                                             r.prompts[0].tokens.begin() + r.prompts[0].history_end);
        const std::string hist_text = env.tok->decode(hist_toks);
        CHECK(!has(hist_text, "to=self"));
    }

    /* Normal thinking (omitted, enable_thinking: true, reasoning_effort: low|medium|high|xhigh)
     * MUST NOT append the closed to=self block! */
    struct OnCase {
        const char* extra;
        const char* want_strength;
    };
    const OnCase on_cases[] = {
        { "",                                        "Reasoning strength: 512." },
        { R"("enable_thinking":true)",               "Reasoning strength: 512." },
        { R"("reasoning_effort":"low")",             "Reasoning strength: 8."   },
        { R"("reasoning_effort":"medium")",          "Reasoning strength: 32."  },
        { R"("reasoning_effort":"high")",            "Reasoning strength: 256." },
        { R"("reasoning_effort":"xhigh")",           "Reasoning strength: 512." },
    };
    for (const OnCase& tc : on_cases) {
        OaiRequest r;
        ApiError e;
        std::string body = R"({"messages":[{"role":"user","content":"17*23?"}])";
        if (tc.extra[0] != '\0') body += std::string(",") + tc.extra;
        body += "}";
        REQUIRE_EQ(env.parse(body, &r, &e), RAD_OK);
        REQUIRE_EQ(r.prompts.size(), 1u);
        const std::string& p = r.prompts[0].text;
        CHECK(has(p, tc.want_strength));
        CHECK(p.ends_with("<|eot|><|start|>assistant"));
        CHECK(!p.ends_with(kClosedAtem));
    }

    /* Deployment default `--reasoning-effort high` MUST NOT override explicit `enable_thinking:false`,
     * and deployment default `--reasoning-effort none` MUST activate True Zero-Thinking on silent
     * requests. */
    {
        OaiLimits lhigh = env.limits();
        lhigh.default_reasoning_effort = "high";
        OaiRequest r;
        ApiError e;
        REQUIRE_EQ(env.parse(R"({"messages":[{"role":"user","content":"hi"}],"enable_thinking":false})",
                             &r, &e, &lhigh),
                   RAD_OK);
        CHECK(has(r.prompts[0].text, "Reasoning strength: 8."));
        CHECK(r.prompts[0].text.ends_with(kClosedAtem));

        /* Omitted request still uses deployment default `high` with normal thinking. */
        OaiRequest ron;
        REQUIRE_EQ(env.parse(R"({"messages":[{"role":"user","content":"hi"}]})", &ron, &e, &lhigh),
                   RAD_OK);
        CHECK(has(ron.prompts[0].text, "Reasoning strength: 256."));
        CHECK(ron.prompts[0].text.ends_with("<|eot|><|start|>assistant"));
    }
    {
        OaiLimits lnone = env.limits();
        lnone.default_reasoning_effort = "none";
        OaiRequest r;
        ApiError e;
        REQUIRE_EQ(env.parse(R"({"messages":[{"role":"user","content":"hi"}]})", &r, &e, &lnone),
                   RAD_OK);
        CHECK(has(r.prompts[0].text, "Reasoning strength: 8."));
        CHECK(r.prompts[0].text.ends_with(kClosedAtem));
    }
}

TEST(muse15_continue_final_add_gen_prompt_false_and_override_idempotency) {
    static constexpr const char* kClosedAtem =
        "<|start|>assistant to=self<|message|><|eom|><|start|>assistant";

    /* 1. continue_final_message and add_generation_prompt: false never append or force low. */
    RealChatEnv env;
    REQUIRE(env.init(kStockMuse15Jinja, "<|begin_of_text|>", "<|eot|>",
                     { "<|start|>", "<|message|>", "<|eom|>", "<|eot|>" },
                     museglimmer::muse_chat_format(), "museglimmer"));
    {
        OaiRequest r;
        ApiError e;
        REQUIRE_EQ(env.parse(
                       R"({"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"The answer is "}],)"
                       R"("continue_final_message":true,"enable_thinking":false})",
                       &r, &e),
                   RAD_OK);
        CHECK(!has(r.prompts[0].text, "to=self<|message|><|eom|>"));
        CHECK(has(r.prompts[0].text, "The answer is "));
    }
    {
        OaiRequest r;
        ApiError e;
        REQUIRE_EQ(env.parse(
                       R"({"messages":[{"role":"user","content":"hi"}],)"
                       R"("add_generation_prompt":false,"enable_thinking":false})",
                       &r, &e),
                   RAD_OK);
        CHECK(!has(r.prompts[0].text, "to=self"));
        CHECK(r.prompts[0].text.ends_with("<|eot|>"));
    }

    /* 2. Custom --override-chat-template already closing to=self is 100% idempotent. */
    RealChatEnv custom;
    REQUIRE(custom.init(kOverrideMuse15Jinja, "<|begin_of_text|>", "<|eot|>",
                        { "<|start|>", "<|message|>", "<|eom|>", "<|eot|>" },
                        museglimmer::muse_chat_format(), "museglimmer"));
    CHECK(!custom.srv->template_nothink_needs_low_effort());
    {
        OaiRequest r;
        ApiError e;
        REQUIRE_EQ(custom.parse(
                       R"({"messages":[{"role":"user","content":"hi"}],"enable_thinking":false})",
                       &r, &e),
                   RAD_OK);
        const std::string& p = r.prompts[0].text;
        CHECK(has(p, "Reasoning strength: 8."));
        CHECK(p.ends_with(kClosedAtem));
        /* Must appear ONCE, never duplicated! */
        const size_t first = p.find("to=self<|message|><|eom|>");
        REQUIRE(first != std::string::npos);
        CHECK_EQ(p.find("to=self<|message|><|eom|>", first + 1), std::string::npos);
    }
}

TEST(muse15_zero_thinking_parser_streaming_guards_grammars_and_endpoints) {
    RealChatEnv env;
    REQUIRE(env.init(kStockMuse15Jinja, "<|begin_of_text|>", "<|eot|>",
                     { "<|start|>", "<|message|>", "<|eom|>", "<|eot|>" },
                     museglimmer::muse_chat_format(), "museglimmer"));

    /* 1. Direct chat & tool-call parsing (both non-streaming & 1-byte streaming) with zero
     *    reasoning tokens and exact content / tool_calls. */
    {
        OaiRequest r;
        ApiError e;
        const json body = {
            { "messages", json::array({ { { "role", "user" }, { "content", "17*23?" } } }) },
            { "tools", sample_tools() },
            { "enable_thinking", false }
        };
        REQUIRE_EQ(env.parse(body.dump(), &r, &e), RAD_OK);
        REQUIRE(r.reply_parser != nullptr);

        /* (a) Direct to=user reply */
        const ParsedMessage m_chat =
            stream_1b_and_verify(*r.reply_parser, " to=user<|message|>391<|eot|>",
                                 /*expect_no_reasoning=*/true);
        CHECK(m_chat.reasoning.empty());
        CHECK_EQ(m_chat.content, std::string("391"));
        CHECK(m_chat.tool_calls.empty());

        /* (b) Direct to=calculate_area tool call */
        const std::string tool_reply_named =
            " to=calculate_area<|message|>\n"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"calculate_area\">\n"
            "<atem:parameter name=\"base\">6</atem:parameter>\n"
            "<atem:parameter name=\"height\">4</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eot|>";
        const ParsedMessage m_tool1 =
            stream_1b_and_verify(*r.reply_parser, tool_reply_named, true);
        CHECK(m_tool1.reasoning.empty());
        CHECK(m_tool1.content.empty());
        REQUIRE_EQ(m_tool1.tool_calls.size(), 1u);
        CHECK_EQ(m_tool1.tool_calls[0].name, std::string("calculate_area"));
        const json a1 = json::parse(m_tool1.tool_calls[0].arguments);
        CHECK_EQ(a1["base"].get<int>(), 6);
        CHECK_EQ(a1["height"].get<int>(), 4);

        /* (c) Direct to=call<|message|><atem:function_calls>... tool call */
        const std::string tool_reply_call =
            " to=call<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"calculate_area\">\n"
            "<atem:parameter name=\"base\">3</atem:parameter>\n"
            "<atem:parameter name=\"height\">5</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eot|>";
        const ParsedMessage m_tool2 =
            stream_1b_and_verify(*r.reply_parser, tool_reply_call, true);
        CHECK(m_tool2.reasoning.empty());
        CHECK(m_tool2.content.empty());
        REQUIRE_EQ(m_tool2.tool_calls.size(), 1u);
        CHECK_EQ(m_tool2.tool_calls[0].name, std::string("calculate_area"));
        const json a2 = json::parse(m_tool2.tool_calls[0].arguments);
        CHECK_EQ(a2["base"].get<int>(), 3);
        CHECK_EQ(a2["height"].get<int>(), 5);

        /* 2. ThinkLoopGuardSeq + CAST think_exit stay Idle/Disabled with zero false triggers! */
        const CastMuseChannelInfo minfo = build_muse_channel_info(*env.vocab);
        REQUIRE(minfo.valid());
        const std::vector<int32_t>& prompt_toks = r.prompts[0].tokens;
        const std::vector<int32_t> reply_toks =
            env.tok->encode(" to=user<|message|>391<|eot|>", false, /*parse_special=*/true);
        const std::vector<int32_t> call_toks =
            env.tok->encode(tool_reply_call, false, /*parse_special=*/true);

        /* effort_off=true (reasoning_effort: "none"|"off") -> Disabled */
        ThinkLoopGuardSeq g_off;
        g_off.init_muse(minfo, prompt_toks, /*effort_off=*/true, /*loop_breaker_enabled=*/true);
        CHECK_EQ(g_off.phase(), ThinkGuardPhase::Disabled);

        /* effort_off=false (enable_thinking: false) -> Idle, stays Idle across to=user & to=call */
        ThinkLoopGuardConfig gcfg{};
        for (const auto& out_toks : { reply_toks, call_toks }) {
            ThinkLoopGuardSeq g;
            g.init_muse(minfo, prompt_toks, /*effort_off=*/false, /*loop_breaker_enabled=*/true);
            CHECK_EQ(g.phase(), ThinkGuardPhase::Idle);
            g.sync_committed(out_toks, gcfg, &minfo);
            CHECK_EQ(g.phase(), ThinkGuardPhase::Idle);
            CHECK_EQ(g.think_tokens(), 0);
            CHECK_EQ(g.latched_trigger(), ThinkGuardTrigger::None);

            CastThinkExitConfig tecfg{};
            tecfg.enabled = true;
            tecfg.max_think_tokens = 16;
            tecfg.ramp_tokens = 4;
            tecfg.think_close_token = minfo.eom_tok;
            std::vector<CastThinkExitRowAction> acts;
            bool base_in_self = true;
            int64_t base_self_body = -1;
            CastMuseChannelState::State st = CastMuseChannelState::InSelf;
            const bool active = cast_think_exit_plan_rows_muse(
                tecfg, minfo, prompt_toks, out_toks, 0.0f, 1.0f, 128, 0, 1,
                nullptr, 0, nullptr, false, &acts, &base_in_self, &base_self_body, &st);
            CHECK(!active);
            CHECK(!base_in_self);
            CHECK_EQ(base_self_body, 0);
            CHECK(acts.empty());
        }
    }

    /* 3. Structured output (response_format json_schema) & tool_choice=required & reasoning_format=none
     *    all compile and accept grammar_prefix cleanly under enable_thinking: false. */
    {
        const json schema_body = {
            { "messages", json::array({ { { "role", "user" }, { "content", "Return JSON" } } }) },
            { "enable_thinking", false },
            { "response_format", {
                { "type", "json_schema" },
                { "json_schema", {
                    { "name", "ans" },
                    { "schema", {
                        { "type", "object" },
                        { "properties", { { "n", { { "type", "integer" } } } } },
                        { "required", json::array({ "n" }) } } } } } } }
        };
        for (const char* rfmt : { "auto", "none" }) {
            json b = schema_body;
            b["reasoning_format"] = rfmt;
            OaiRequest r;
            ApiError e;
            REQUIRE_EQ(env.parse(b.dump(), &r, &e), RAD_OK);
            REQUIRE(!r.sp.grammar.empty());
            check_grammar_accepts_reply(env, r, " to=user<|message|>{\"n\":42}");
        }

        const json req_tool = {
            { "messages", json::array({ { { "role", "user" }, { "content", "Area" } } }) },
            { "tools", sample_tools() },
            { "tool_choice", "required" },
            { "enable_thinking", false }
        };
        OaiRequest rt;
        ApiError et;
        REQUIRE_EQ(env.parse(req_tool.dump(), &rt, &et), RAD_OK);
        REQUIRE(!rt.sp.grammar.empty());
        check_grammar_accepts_reply(
            env, rt,
            " to=calculate_area<|message|>\n<atem:function_calls>\n"
            "<atem:invoke name=\"calculate_area\">\n"
            "<atem:parameter name=\"base\">6</atem:parameter>\n"
            "<atem:parameter name=\"height\">4</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls>");
    }

    /* 4. End-to-end HTTP: /v1/chat/completions (non-streaming JSON omits reasoning_content),
     *    /v1/messages (Anthropic thinking.type=disabled), /v1/responses (reasoning.effort=none),
     *    and /tokenize token-count parity across all spellings + continue_final_message + default none. */
    {
        env.sched.reply_tokens =
            env.tok->encode(" to=user<|message|>391<|eot|>", false, /*parse_special=*/true);
        const std::string req_body =
            R"({"messages":[{"role":"user","content":"17*23?"}],"enable_thinking":false})";
        const HttpResponse resp = env.post("/v1/chat/completions", req_body);
        REQUIRE_EQ(resp.status, 200);
        const json j = json::parse(resp.body);
        const json& msg = j["choices"][0]["message"];
        CHECK_EQ(msg["content"].get<std::string>(), std::string("391"));
        CHECK(!msg.contains("reasoning_content") || msg["reasoning_content"].is_null());

        const int64_t chat_prompt_len = (int64_t)env.sched.seen.back().prompt.size();
        for (const char* tok_body : {
                 R"({"messages":[{"role":"user","content":"17*23?"}],"enable_thinking":false})",
                 R"({"messages":[{"role":"user","content":"17*23?"}],"reasoning_effort":"none"})",
                 R"({"messages":[{"role":"user","content":"17*23?"}],"thinking":{"type":"disabled"}})",
                 R"({"messages":[{"role":"user","content":"17*23?"}],"reasoning":{"enabled":false}})" }) {
            const HttpResponse tok_resp = env.post("/tokenize", tok_body);
            REQUIRE_EQ(tok_resp.status, 200);
            CHECK_EQ(json::parse(tok_resp.body)["count"].get<int64_t>(), chat_prompt_len);
        }

        /* continue_final_message: true parity between /v1/chat/completions and /tokenize. */
        {
            const std::string cf_body =
                R"({"messages":[{"role":"user","content":"17*23?"},{"role":"assistant","content":"Ans: "}],)"
                R"("continue_final_message":true,"enable_thinking":false})";
            OaiRequest rcf;
            ApiError ecf;
            REQUIRE_EQ(env.parse(cf_body, &rcf, &ecf), RAD_OK);
            const HttpResponse tok_cf = env.post("/tokenize", cf_body);
            REQUIRE_EQ(tok_cf.status, 200);
            CHECK_EQ(json::parse(tok_cf.body)["count"].get<int64_t>(),
                     (int64_t)rcf.prompts[0].tokens.size());
        }

        /* Deployment default --reasoning-effort none parity in /tokenize. */
        {
            ServerOptions def_none_opts;
            def_none_opts.default_reasoning_effort = "none";
            RealChatEnv def_env;
            REQUIRE(def_env.init(kStockMuse15Jinja, "<|begin_of_text|>", "<|eot|>",
                                 { "<|start|>", "<|message|>", "<|eom|>", "<|eot|>" },
                                 museglimmer::muse_chat_format(), "museglimmer", def_none_opts));
            const HttpResponse tok_def = def_env.post(
                "/tokenize", R"({"messages":[{"role":"user","content":"17*23?"}]})");
            REQUIRE_EQ(tok_def.status, 200);
            CHECK_EQ(json::parse(tok_def.body)["count"].get<int64_t>(), chat_prompt_len);
        }

        const HttpResponse aresp = env.post(
            "/v1/messages",
            R"({"model":"test-model","max_tokens":32,"thinking":{"type":"disabled"},)"
            R"("messages":[{"role":"user","content":"17*23?"}]})");
        REQUIRE_EQ(aresp.status, 200);
        CHECK_EQ((int64_t)env.sched.seen.back().prompt.size(), chat_prompt_len);

        const HttpResponse rresp = env.post(
            "/v1/responses",
            R"({"input":"17*23?","reasoning":{"effort":"none"}})");
        REQUIRE_EQ(rresp.status, 200);
        CHECK_EQ((int64_t)env.sched.seen.back().prompt.size(), chat_prompt_len);
    }
}

/* ================================================================== 2. NemoChonk (Mistral v15) */

TEST(nemochonk_mistral_v15_universal_zero_thinking) {
    const std::string jinja = read_text_file(
        std::string(RAD_CHAT_FIXTURES) + "/../../../deploy/chat-templates/mistrallarge5.jinja");
    REQUIRE(!jinja.empty());

    RealChatEnv env;
    REQUIRE(env.init(jinja, "<s>", "</s>",
                     { "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]",
                       "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
                       "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]" },
                     mistrallarge5::mistrallarge5_chat_format(), "mistrallarge5"));

    CHECK(env.srv->template_off_efforts().empty());
    CHECK(!env.srv->template_nothink_needs_low_effort()); /* template already reads enable_thinking */

    /* 1. All thinking-OFF spellings keep {"reasoning_effort": "low"} AND append [THINK][/THINK]. */
    for (const char* extra : {
             R"("enable_thinking":false)",
             R"("chat_template_kwargs":{"enable_thinking":false})",
             R"("reasoning_effort":"none")",
             R"("reasoning_effort":"off")",
             R"("reasoning_effort":"minimal")",
             R"("thinking":{"type":"disabled"})",
             R"("reasoning":{"enabled":false})",
             R"("reasoning":{"effort":"none"})" }) {
        OaiRequest r;
        ApiError e;
        const std::string body =
            std::string(R"({"messages":[{"role":"user","content":"Hello"}],)") + extra + "}";
        REQUIRE_EQ(env.parse(body, &r, &e), RAD_OK);
        REQUIRE_EQ(r.prompts.size(), 1u);
        const std::string& p = r.prompts[0].text;
        CHECK(has(p, R"([MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS])"));
        CHECK(p.ends_with("[/INST][THINK][/THINK]"));
        /* history_end lands right after [/INST]. */
        CHECK(r.prompts[0].history_end > 0);
        const std::vector<int32_t> htoks(r.prompts[0].tokens.begin(),
                                         r.prompts[0].tokens.begin() + r.prompts[0].history_end);
        CHECK(!has(env.tok->decode(htoks), "[THINK]"));
    }

    /* 2. Deployment default `--reasoning-effort high` overridden by explicit enable_thinking:false. */
    {
        OaiLimits lhigh = env.limits();
        lhigh.default_reasoning_effort = "high";
        OaiRequest r;
        ApiError e;
        REQUIRE_EQ(env.parse(R"({"messages":[{"role":"user","content":"Hello"}],"enable_thinking":false})",
                             &r, &e, &lhigh),
                   RAD_OK);
        CHECK(has(r.prompts[0].text, R"({"reasoning_effort": "low"})"));
        CHECK(r.prompts[0].text.ends_with("[/INST][THINK][/THINK]"));
    }

    /* 3. Multi-turn post-tool turn ending in [/TOOL_RESULTS] ALSO appends [THINK][/THINK]. */
    {
        const json mt = {
            { "messages", json::parse(R"([
                {"role":"user","content":"Weather in Paris?"},
                {"role":"assistant","content":"","tool_calls":[
                  {"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
                {"role":"tool","tool_call_id":"c1","content":"21 C"}
            ])") },
            { "tools", sample_tools() },
            { "enable_thinking", false }
        };
        OaiRequest r;
        ApiError e;
        REQUIRE_EQ(env.parse(mt.dump(), &r, &e), RAD_OK);
        CHECK(r.prompts[0].text.ends_with("[/TOOL_RESULTS][THINK][/THINK]"));
    }

    /* 4. Normal thinking (omitted, enable_thinking: true, reasoning_effort: low|high|max) does NOT
     *    append [THINK][/THINK]. */
    for (const char* extra : { "", R"("enable_thinking":true)", R"("reasoning_effort":"low")",
                               R"("reasoning_effort":"high")", R"("reasoning_effort":"max")" }) {
        OaiRequest r;
        ApiError e;
        std::string body = R"({"messages":[{"role":"user","content":"Hello"}]})";
        if (extra[0] != '\0') body = R"({"messages":[{"role":"user","content":"Hello"}],)" + std::string(extra) + "}";
        REQUIRE_EQ(env.parse(body, &r, &e), RAD_OK);
        CHECK(r.prompts[0].text.ends_with("[/INST]"));
        CHECK(!r.prompts[0].text.ends_with("[THINK][/THINK]"));
    }

    /* 5. continue_final_message & add_generation_prompt: false do NOT append [THINK][/THINK]. */
    {
        OaiRequest r;
        ApiError e;
        REQUIRE_EQ(env.parse(
                       R"({"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Answer: "}],)"
                       R"("continue_final_message":true,"enable_thinking":false})",
                       &r, &e),
                   RAD_OK);
        CHECK(!r.prompts[0].text.ends_with("[THINK][/THINK]"));
        CHECK(r.prompts[0].text.ends_with("Answer: "));
    }
    {
        OaiRequest r;
        ApiError e;
        REQUIRE_EQ(env.parse(
                       R"({"messages":[{"role":"user","content":"Hi"}],)"
                       R"("add_generation_prompt":false,"enable_thinking":false})",
                       &r, &e),
                   RAD_OK);
        CHECK(r.prompts[0].text.ends_with("[/INST]"));
    }

    /* 6. Mistral response parsing (chat + [TOOL_CALLS], non-streaming & 1-byte streaming) +
     *    ThinkLoopGuardSeq enters Disabled via reasoning_prompt_closed_think! */
    {
        const json body = {
            { "messages", json::array({ { { "role", "user" }, { "content", "Weather?" } } }) },
            { "tools", sample_tools() },
            { "enable_thinking", false }
        };
        OaiRequest r;
        ApiError e;
        REQUIRE_EQ(env.parse(body.dump(), &r, &e), RAD_OK);
        REQUIRE(r.reply_parser != nullptr);

        const ParsedMessage m_chat =
            stream_1b_and_verify(*r.reply_parser, "391</s>", /*expect_no_reasoning=*/true);
        CHECK(m_chat.reasoning.empty());
        CHECK_EQ(m_chat.content, std::string("391"));
        CHECK(m_chat.tool_calls.empty());

        const ParsedMessage m_tool = stream_1b_and_verify(
            *r.reply_parser, R"([TOOL_CALLS]get_weather[ARGS]{"city":"Paris"}</s>)", true);
        CHECK(m_tool.reasoning.empty());
        CHECK(m_tool.content.empty());
        REQUIRE_EQ(m_tool.tool_calls.size(), 1u);
        CHECK_EQ(m_tool.tool_calls[0].name, std::string("get_weather"));
        CHECK_EQ(json::parse(m_tool.tool_calls[0].arguments)["city"].get<std::string>(),
                 std::string("Paris"));

        /* Prompt ends with `[THINK][/THINK]` -> reasoning_prompt_closed_think == true ->
         * ThinkLoopGuardSeq enters Disabled even when effort_off == false! */
        CHECK(reasoning_prompt_closed_think(r.prompts[0].tokens, r.sp.reasoning));
        ThinkLoopGuardSeq g;
        g.init_span(r.sp.reasoning, r.prompts[0].tokens, /*probe_prompt_open=*/true,
                    /*effort_off=*/false, /*loop_breaker_enabled=*/true);
        CHECK_EQ(g.phase(), ThinkGuardPhase::Disabled);
    }

    /* 7. Structured output (response_format json_schema) & tool_choice=required with
     *    enable_thinking: false compile and accept grammar_prefix cleanly. */
    {
        const json schema_body = {
            { "messages", json::array({ { { "role", "user" }, { "content", "Return JSON" } } }) },
            { "enable_thinking", false },
            { "response_format", {
                { "type", "json_schema" },
                { "json_schema", {
                    { "name", "ans" },
                    { "schema", {
                        { "type", "object" },
                        { "properties", { { "n", { { "type", "integer" } } } } },
                        { "required", json::array({ "n" }) } } } } } } }
        };
        for (const char* rfmt : { "auto", "none" }) {
            json b = schema_body;
            b["reasoning_format"] = rfmt;
            OaiRequest r;
            ApiError e;
            REQUIRE_EQ(env.parse(b.dump(), &r, &e), RAD_OK);
            REQUIRE(!r.sp.grammar.empty());
            check_grammar_accepts_reply(env, r, "{\"n\":42}");
        }

        const json req_tool = {
            { "messages", json::array({ { { "role", "user" }, { "content", "Weather" } } }) },
            { "tools", sample_tools() },
            { "tool_choice", "required" },
            { "enable_thinking", false }
        };
        OaiRequest rt;
        ApiError et;
        REQUIRE_EQ(env.parse(req_tool.dump(), &rt, &et), RAD_OK);
        REQUIRE(!rt.sp.grammar.empty());
        check_grammar_accepts_reply(env, rt, R"([TOOL_CALLS]get_weather[ARGS]{"city":"Paris"})");
    }

    /* 8. Idempotency if a custom Mistral template already emits `[THINK][/THINK]`. */
    {
        const std::string custom_jinja =
            "{{- bos_token ~ '[INST]' ~ messages[0]['content'] ~ '[/INST]' -}}"
            "{%- if enable_thinking is defined and enable_thinking == false -%}[THINK][/THINK]{%- endif -%}";
        RealChatEnv custom;
        REQUIRE(custom.init(custom_jinja, "<s>", "</s>",
                            { "[INST]", "[/INST]", "[THINK]", "[/THINK]" },
                            mistrallarge5::mistrallarge5_chat_format(), "mistrallarge5"));
        OaiRequest r;
        ApiError e;
        REQUIRE_EQ(custom.parse(R"({"messages":[{"role":"user","content":"Hi"}],"enable_thinking":false})",
                                &r, &e),
                   RAD_OK);
        CHECK_EQ(r.prompts[0].text, std::string("<s>[INST]Hi[/INST][THINK][/THINK]"));
    }
}

/* ================================================================== 3. Zero-Impact Parity */

TEST(qwen4_qwen38_gemma4_harmony_and_non_reasoning_unchanged) {
    /* 1. Qwen4, Qwen3.8, Gemma-4: 100% bit-identical to raw ChatTemplateBridge::apply. */
    struct ShippedCase {
        const char* rel_path;
        const char* bos;
        const char* eos;
        std::vector<std::string> specials;
        const RadChatFormat* fmt;
        const char* plugin;
    };
    const RadChatFormat* gemma4_fmt = rad::arch::gemma4_chat_format();
    const ShippedCase shipped[] = {
        { "qwen4/chat_template.jinja",   "", "<|im_end|>",
          { "<|im_start|>", "<|im_end|>", "<think>", "</think>" }, nullptr, "" },
        { "qwen3.8/chat_template.jinja", "", "<|im_end|>",
          { "<|im_start|>", "<|im_end|>", "<think>", "</think>" }, nullptr, "" },
        { "gemma4/chat_template.jinja",  "<bos>", "<eos>",
          { "<|turn>", "<turn|>", "<|channel>", "<channel|>" }, gemma4_fmt, "gemma4" },
    };
    const json hello = json::parse(R"([{"role":"user","content":"Hello"}])");
    for (const ShippedCase& sc : shipped) {
        const std::string src = read_text_file(std::string(RAD_CHAT_FIXTURES) + "/" + sc.rel_path);
        REQUIRE(!src.empty());
        RealChatEnv env;
        REQUIRE(env.init(src, sc.bos, sc.eos, sc.specials, sc.fmt, sc.plugin));
        CHECK(!env.srv->template_nothink_needs_low_effort());

        for (bool think : { false, true }) {
            ChatRenderOptions raw_opt;
            raw_opt.enable_thinking = think;
            ChatRender raw;
            std::string why;
            REQUIRE_EQ(env.chat->apply(hello, json::array(), raw_opt, &raw, &why), RAD_OK);

            OaiRequest req;
            ApiError err;
            const std::string body =
                std::string(R"({"messages":[{"role":"user","content":"Hello"}],"enable_thinking":)") +
                (think ? "true}" : "false}");
            REQUIRE_EQ(env.parse(body, &req, &err), RAD_OK);
            CHECK_EQ(req.prompts[0].text, raw.prompt);
        }
    }

    /* 2. GPT-OSS (Harmony): ends with `<|start|>assistant` with `<|channel|>analysis<|message|>`,
     *    MUST NOT receive Muse ` to=self<|message|><|eom|><|start|>assistant`! */
    {
        const std::string harmony_jinja =
            "{%- for m in messages -%}<|start|>{{ m.role }}<|message|>{{ m.content }}<|end|>{%- endfor -%}"
            "{%- if add_generation_prompt -%}<|start|>assistant{%- endif -%}";
        RadChatFormat hfmt{};
        hfmt.struct_size = sizeof(hfmt);
        hfmt.name = "plugin:gptoss";
        hfmt.reasoning_open = "<|channel|>analysis<|message|>";
        hfmt.reasoning_close = "<|end|>";
        hfmt.reasoning_in_prompt = RAD_CHAT_THINK_NEVER;
        hfmt.content_open = "<|channel|>final<|message|>";
        hfmt.args_form = RAD_CHAT_ARGS_HARMONY;

        RealChatEnv env;
        REQUIRE(env.init(harmony_jinja, "", "<|return|>",
                         { "<|start|>", "<|message|>", "<|channel|>", "<|end|>", "<|return|>" },
                         &hfmt, "gptoss"));
        OaiRequest r;
        ApiError e;
        REQUIRE_EQ(env.parse(R"({"messages":[{"role":"user","content":"Hi"}],"enable_thinking":false})",
                             &r, &e),
                   RAD_OK);
        CHECK_EQ(r.prompts[0].text, std::string("<|start|>user<|message|>Hi<|end|><|start|>assistant"));
        CHECK(!has(r.prompts[0].text, "to=self"));
    }

    /* 3. Non-reasoning Mistral/Llama-2 (`[/INST]`, NO `[THINK]`/`[/THINK]` tokens in tokenizer):
     *    100% untouched on `enable_thinking: false` and `reasoning_effort: "none"`. */
    {
        const std::string llama2_jinja =
            "{{- bos_token -}}{%- for m in messages -%}[INST]{{ m.content }}[/INST]{%- endfor -%}";
        RealChatEnv env;
        REQUIRE(env.init(llama2_jinja, "<s>", "</s>", { "[INST]", "[/INST]" }));
        CHECK(!env.srv->template_nothink_needs_low_effort());
        for (const char* extra : { R"("enable_thinking":false)", R"("reasoning_effort":"none")" }) {
            OaiRequest r;
            ApiError e;
            const std::string body =
                std::string(R"({"messages":[{"role":"user","content":"Hi"}],)") + extra + "}";
            REQUIRE_EQ(env.parse(body, &r, &e), RAD_OK);
            CHECK_EQ(r.prompts[0].text, std::string("<s>[INST]Hi[/INST]"));
        }
    }

    /* 4. Non-reasoning ChatML: 100% untouched. */
    {
        RealChatEnv env;
        REQUIRE(env.init(ChatTemplate::chatml_source(), "", "<|im_end|>",
                         { "<|im_start|>", "<|im_end|>" }));
        CHECK(!env.srv->template_nothink_needs_low_effort());
        OaiRequest r;
        ApiError e;
        REQUIRE_EQ(env.parse(R"({"messages":[{"role":"user","content":"Hi"}],"enable_thinking":false})",
                             &r, &e),
                   RAD_OK);
        CHECK_EQ(r.prompts[0].text, std::string("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"));
    }

    /* 5. Inkling 2 ladder (none|minimal|low|medium|high, no enable_thinking): untouched! */
    {
        const std::string inkling_jinja =
            "{%- set ladder = {'none': 0.0, 'minimal': 0.1, 'low': 0.2, 'medium': 0.7, 'high': 0.9} -%}"
            "{%- set e = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 'high' -%}"
            "{%- if e not in ladder -%}{{- raise_exception('Unknown: ' ~ e) -}}{%- endif -%}"
            "{{- '<sys>' ~ ladder[e] ~ '</sys>' -}}"
            "{%- for m in messages -%}<{{ m.role }}>{{ m.content }}{%- endfor -%}"
            "{%- if add_generation_prompt -%}<model>{%- endif -%}";
        RealChatEnv env;
        REQUIRE(env.init(inkling_jinja, "", "</s>", {}));
        CHECK(!env.srv->template_nothink_needs_low_effort());
        REQUIRE_EQ(env.srv->template_off_efforts().size(), 2u);
        OaiRequest r;
        ApiError e;
        REQUIRE_EQ(env.parse(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"none"})",
                             &r, &e),
                   RAD_OK);
        CHECK(has(r.prompts[0].text, "<sys>0</sys>") || has(r.prompts[0].text, "<sys>0.0</sys>"));
        CHECK(r.prompts[0].text.ends_with("<model>"));

        /* With deployment default `--reasoning-effort low`, sending `enable_thinking: false` on a
         * ladder template must keep `low` (never bump upward to the template's own default `high`). */
        OaiLimits llow = env.limits();
        llow.default_reasoning_effort = "low";
        OaiRequest rlow;
        REQUIRE_EQ(env.parse(R"({"messages":[{"role":"user","content":"Hi"}],"enable_thinking":false})",
                             &rlow, &e, &llow),
                   RAD_OK);
        CHECK(has(rlow.prompts[0].text, "<sys>0.2</sys>"));
        CHECK(!has(rlow.prompts[0].text, "<sys>0.9</sys>"));
    }

    /* 6. Shipped Hunyuan V3 (`hyv3/chat_template.jinja`): defaults to `no_think` (closed
     *    `<think></think>`), ignores `enable_thinking`, and `"low"` opens `<think>`.
     *    `probe_nothink_needs_low_effort` MUST return false so thinking-OFF is never inverted ON! */
    {
        const std::string hyv3_src =
            read_text_file(std::string(RAD_CHAT_FIXTURES) + "/hyv3/chat_template.jinja");
        REQUIRE(!hyv3_src.empty());
        RealChatEnv env;
        REQUIRE(env.init(hyv3_src, "<|startoftext|>", "<|eos|>",
                         { "<|startoftext|>", "<|eos|>", "<think>", "</think>" }));
        CHECK(!env.srv->template_nothink_needs_low_effort());
        for (const char* extra : { R"("enable_thinking":false)", R"("reasoning_effort":"none")" }) {
            OaiRequest r;
            ApiError e;
            const std::string body =
                std::string(R"({"messages":[{"role":"user","content":"Hi"}],)") + extra + "}";
            REQUIRE_EQ(env.parse(body, &r, &e), RAD_OK);
            CHECK(has(r.prompts[0].text, "reasoning_effort:no_think"));
            CHECK(!has(r.prompts[0].text, "reasoning_effort:low"));
        }
    }

    /* 7. Strict `"none"`-default ladder (`{"none", "low"}`, default `"none"`, ignores
     *    `enable_thinking`): MUST NOT promote thinking-OFF from `"none"` up to `"low"`! */
    {
        const std::string none_dflt_jinja =
            "{%- set ladder = {'none': 'OFF', 'low': 'LOW'} -%}"
            "{%- set e = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 'none' -%}"
            "{%- if e not in ladder -%}{{- raise_exception('Unknown: ' ~ e) -}}{%- endif -%}"
            "{{- '<sys>' ~ ladder[e] ~ '</sys>' -}}"
            "{%- for m in messages -%}<{{ m.role }}>{{ m.content }}{%- endfor -%}"
            "{%- if add_generation_prompt -%}<assistant>{%- endif -%}";
        RealChatEnv env;
        REQUIRE(env.init(none_dflt_jinja, "", "</s>", {}));
        CHECK(!env.srv->template_nothink_needs_low_effort());
        OaiRequest r;
        ApiError e;
        REQUIRE_EQ(env.parse(R"({"messages":[{"role":"user","content":"Hi"}],"enable_thinking":false})",
                             &r, &e),
                   RAD_OK);
        CHECK(has(r.prompts[0].text, "<sys>OFF</sys>"));
        CHECK(!has(r.prompts[0].text, "<sys>LOW</sys>"));
    }

    /* 8. Non-strict `"none"`-default whitelist (`reasoning_effort in ['none','low','high'] else 'none'`):
     *    accepts unknown words by falling back to `'none'`; MUST return false and stay OFF! */
    {
        const std::string nonstrict_none_jinja =
            "{%- set e = reasoning_effort if (reasoning_effort is defined and reasoning_effort in ['none', 'low', 'high']) else 'none' -%}"
            "{{- '<sys>' ~ e ~ '</sys>' -}}"
            "{%- for m in messages -%}<{{ m.role }}>{{ m.content }}{%- endfor -%}"
            "{%- if add_generation_prompt -%}<assistant>{%- endif -%}";
        RealChatEnv env;
        REQUIRE(env.init(nonstrict_none_jinja, "", "</s>", {}));
        CHECK(!env.srv->template_nothink_needs_low_effort());
        for (const char* extra : { R"("enable_thinking":false)", R"("reasoning_effort":"none")" }) {
            OaiRequest r;
            ApiError e;
            const std::string body =
                std::string(R"({"messages":[{"role":"user","content":"Hi"}],)") + extra + "}";
            REQUIRE_EQ(env.parse(body, &r, &e), RAD_OK);
            CHECK(has(r.prompts[0].text, "<sys>none</sys>"));
            CHECK(!has(r.prompts[0].text, "<sys>low</sys>"));
        }
    }
}

#else /* !RAD_OMNI_ONLY: verify stock behavior compiles & remains completely unchanged */

TEST(universal_zero_thinking_disabled_without_rad_omni_only) {
    RealChatEnv env;
    REQUIRE(env.init(kStockMuse15Jinja, "<|begin_of_text|>", "<|eot|>",
                     { "<|start|>", "<|message|>", "<|eom|>", "<|eot|>" },
                     museglimmer::muse_chat_format(), "museglimmer"));
    OaiRequest r;
    ApiError e;
    REQUIRE_EQ(env.parse(R"({"messages":[{"role":"user","content":"Hi"}],"enable_thinking":false})",
                         &r, &e),
               RAD_OK);
    CHECK(r.prompts[0].text.ends_with("<|eot|><|start|>assistant"));
    CHECK(!has(r.prompts[0].text, "to=self<|message|><|eom|>"));
}

#endif /* RAD_OMNI_ONLY */

RAD_TEST_MAIN()

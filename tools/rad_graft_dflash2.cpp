/* rad-graft-dflash2 -- fast CPU-only DFlash2 drafter grafter onto an existing .rad or .omni
 * container (e.g. NemoChonk-Nano-95B-A7B IQ8R / KTQ).
 *
 * Key invariants:
 *   1. Opens .omni directly via OmniFile + RadFile::open_slice(weights_section) or plain .rad.
 *   2. Copies existing trunk weights verbatim (verifying output.weight is byte-unchanged).
 *   3. --strip-mtp removes mtp.* weight entries AND mtp.* metadata keys cleanly.
 *   4. --replace-dflash strips existing dflash.* weights and dflash.* / draft.* metadata keys
 *      cleanly; under --head auto/u2/i8, a compatible full-vocab unpermuted base
 *      dflash.draft_head.weight (or mtp.draft_head.weight) is raw-copied verbatim (zero
 *      double-quantization) when the newly declared drafter declares dflash.draft_head.weight,
 *      and stripped when the drafter uses the shared target head (w_thead) or --head shared.
 *   5. Fails closed if the drafter directory ships a learned mask_embedding.safetensors or an
 *      unconsumed mask_embedding tensor not declared as dflash.mask_embedding by the arch.
 *   6. Quantizes/packs dflash.* weights via the architecture plugin's own declare() + optional
 *      recipe rules (quantise_weight) and validates the sealed container at max_spec=0, 7, and
 *      trained block_size-1 before atomic publish.
 */
#include "iface.h"
#include "format/checkpoint.h"
#include "format/omni.h"
#include "format/quantise.h"
#include "format/recipe.h"
#include "format/safetensors.h"
#include "text/tokenizer.h"
#include "format/crypto_hash.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace rad {
namespace {

enum class HeadMode { Auto, U2, I8, Shared };

struct GraftArgs {
    std::string base_path;
    std::string draft_dir;
    std::string out_path;
    std::string recipe_path;
    std::string bf16_head_dir;
    std::string tap_mode;
    std::string home;
    std::vector<std::string> hierarchy;
    HeadMode head_mode = HeadMode::Auto;
    bool strip_mtp = false;
    bool replace_dflash = false;
    bool plan_only = false;
};

void usage() {
    std::fprintf(stderr,
        "usage: rad-graft-dflash2 <base.rad|base.omni> --draft <dflash2_dir> -o <out.rad>\n"
        "                         [--recipe <file.recipe>] [--head auto|u2|i8|shared]\n"
        "                         [--bf16-head <safetensors_dir>] [--tap-mode <mode>]\n"
        "                         [--strip-mtp] [--replace-dflash] [--plan-only]\n"
        "                         [--home <dir>] [--kernels <list>]\n");
}

bool is_mtp_meta(std::string_view k) {
    return k.starts_with("mtp.");
}

bool is_draft_meta(std::string_view k) {
    return k.starts_with("draft.");
}

bool is_dflash_meta(std::string_view k) {
    return k.starts_with("dflash.");
}

const char* head_mode_name(HeadMode mode) {
    switch (mode) {
        case HeadMode::Auto:   return "auto";
        case HeadMode::U2:     return "u2";
        case HeadMode::I8:     return "i8";
        case HeadMode::Shared: return "shared";
    }
    return "unknown";
}

std::string enc_str(const RadEncoding& e) {
    char buf[128];
    rad_enc_format(&e, buf, sizeof buf);
    return buf;
}

/* Exact encodings supported by arch/common/rad_block_dflash2.h for dflash.draft_head.weight:
 *   - U2:   affine, untransformed, 3 planes: codes=u2[1x1], scale=f16[1x128], zero=u8[1x128]
 *   - I8:   affine, untransformed, 2 planes: codes=i8[1x1], scale=f16[1x128]
 *   - BF16: plain,  untransformed, 1 plane:  codes=bf16[1x1] */
bool is_u2_draft_head_enc(const RadEncoding& e) {
    if (!rad_enc_is(&e, "affine") || e.n_planes != 3 || e.transform[0]) return false;
    if (e.plane[0].kind != RAD_PLANE_TILED || e.plane[0].dtype != RAD_U2 ||
        e.plane[0].block[0] != 1 || e.plane[0].block[1] != 1) return false;
    const RadEncPlane* sc = rad_enc_plane(&e, "scale");
    const RadEncPlane* zp = rad_enc_plane(&e, "zero");
    return sc && sc->kind == RAD_PLANE_TILED && sc->dtype == RAD_F16 &&
           sc->block[0] == 1 && sc->block[1] == 128 &&
           zp && zp->kind == RAD_PLANE_TILED && zp->dtype == RAD_U8 &&
           zp->block[0] == 1 && zp->block[1] == 128;
}

bool is_i8_draft_head_enc(const RadEncoding& e) {
    if (!rad_enc_is(&e, "affine") || e.n_planes != 2 || e.transform[0]) return false;
    if (e.plane[0].kind != RAD_PLANE_TILED || e.plane[0].dtype != RAD_I8 ||
        e.plane[0].block[0] != 1 || e.plane[0].block[1] != 1) return false;
    const RadEncPlane* sc = rad_enc_plane(&e, "scale");
    return sc && sc->kind == RAD_PLANE_TILED && sc->dtype == RAD_F16 &&
           sc->block[0] == 1 && sc->block[1] == 128;
}

bool is_bf16_draft_head_enc(const RadEncoding& e) {
    return rad_enc_is(&e, "plain") && e.n_planes == 1 && !e.transform[0] &&
           e.plane[0].kind == RAD_PLANE_TILED && e.plane[0].dtype == RAD_BF16 &&
           e.plane[0].block[0] == 1 && e.plane[0].block[1] == 1;
}

bool draft_head_enc_matches_mode(const RadEncoding& e, HeadMode mode) {
    switch (mode) {
        case HeadMode::U2:     return is_u2_draft_head_enc(e);
        case HeadMode::I8:     return is_i8_draft_head_enc(e);
        case HeadMode::Auto:   return is_u2_draft_head_enc(e) || is_i8_draft_head_enc(e) ||
                                      is_bf16_draft_head_enc(e);
        case HeadMode::Shared: return false;
    }
    return false;
}

bool is_mask_embedding_tensor(std::string_view name) {
    return name == "mask_embedding" ||
           name == "mask_embedding.weight" ||
           name.ends_with(".mask_embedding") ||
           name.ends_with(".mask_embedding.weight");
}

/* Detect learned mask embeddings shipped either inside draft_ck's tensors or as separate
 * .safetensors files (e.g. DominicVonk's mask_embedding.safetensors sidecar) so grafting
 * fails closed whenever the target architecture does not declare dflash.mask_embedding. */
int detect_draft_mask_embedding(const std::string& draft_dir, const Checkpoint& draft_ck,
                                std::string* found_desc) {
    found_desc->clear();
    for (const SrcTensor& t : draft_ck.tensors()) {
        if (is_mask_embedding_tensor(t.name)) {
            *found_desc = fmt("tensor '%s'", t.name.c_str());
            return RAD_OK;
        }
    }
    std::error_code ec;
    std::vector<std::filesystem::path> st_files;
    for (std::filesystem::directory_iterator it(draft_dir, ec), end;
         !ec && it != end; it.increment(ec)) {
        const std::filesystem::directory_entry& entry = *it;
        const std::string fname = entry.path().filename().string();
        if (fname == "mask_embedding.safetensors") {
            *found_desc = "file 'mask_embedding.safetensors'";
            return RAD_OK;
        }
        if (!fname.ends_with(".safetensors")) continue;
        std::error_code fec;
        const bool is_reg = entry.is_regular_file(fec);
        if (fec) {
            RAD_ERR("rad-graft-dflash2: cannot stat safetensors entry '%s': %s",
                    entry.path().string().c_str(), fec.message().c_str());
            return RAD_E_IO;
        }
        if (!is_reg) continue;
        st_files.push_back(entry.path());
    }
    if (ec) {
        RAD_ERR("rad-graft-dflash2: cannot scan draft directory '%s': %s",
                draft_dir.c_str(), ec.message().c_str());
        return RAD_E_IO;
    }
    std::sort(st_files.begin(), st_files.end());
    for (const auto& p : st_files) {
        SafeTensorsFile st;
        const int rc = st.open(p.string());
        if (rc != RAD_OK) {
            RAD_ERR("rad-graft-dflash2: failed to inspect safetensors file '%s' (%d)",
                    p.string().c_str(), rc);
            return rc;
        }
        for (const StTensor& t : st.tensors()) {
            if (is_mask_embedding_tensor(t.name)) {
                *found_desc = fmt("tensor '%s' in '%s'",
                                  t.name.c_str(), p.filename().string().c_str());
                return RAD_OK;
            }
        }
    }
    return RAD_OK;
}

std::string meta_value_str(const RadFile& f, const RadFileKV& kv) {
    if (kv.type == RAD_P_INT) return std::to_string(kv.v.i);
    if (kv.type == RAD_KV_F64) return fmt("%.17g", kv.v.f);
    return f.str(kv.v.s);
}

struct PendingOutput {
    std::string dir, path;
    ~PendingOutput() {
        if (dir.empty()) return;
        ::unlink(path.c_str());
        ::unlink((path + ".blob.tmp").c_str());
        ::rmdir(dir.c_str());
    }
    int begin(const std::string& out) {
        std::string pattern = out + ".tmp-XXXXXX";
        if (!::mkdtemp(pattern.data())) {
            RAD_ERR("%s: cannot stage output: %s", out.c_str(), std::strerror(errno));
            return RAD_E_IO;
        }
        dir = std::move(pattern);
        path = dir + "/model.rad";
        return RAD_OK;
    }
};

int copy_vocab(RadWriter& writer, const RadFile& base, bool aux) {
    const VocabSection section = aux ? base.aux_vocab() : base.vocab();
    if (!section) return RAD_OK;
    if (section.h->flags & ~uint64_t(RAD_VOCAB_IGNORE_MERGES)) {
        RAD_ERR("rad-graft-dflash2: %svocabulary carries unsupported flags 0x%llx",
                aux ? "auxiliary " : "", (unsigned long long)section.h->flags);
        return RAD_E_UNSUPPORTED;
    }
    VocabBuild vocab;
    RAD_TRY(vocab_deserialize(base.base(), base.size(), section.h, vocab));
    struct Sink : StringSink {
        RadWriter& writer;
        explicit Sink(RadWriter& w) : writer(w) {}
        rad_stroff intern(std::string_view s) override { return writer.intern_string(s); }
    } sink(writer);
    std::vector<uint8_t> blob;
    RAD_TRY(vocab_serialize(vocab, sink, 0, blob));
    return aux ? writer.set_aux_vocab_section(blob.data(), blob.size())
               : writer.set_vocab_section(blob.data(), blob.size());
}

int hash_entry(const RadFile& f, const RadFileEntry& e, std::string* hex_out) {
    Sha256 h;
    constexpr int64_t kChunk = 4 << 20;
    std::vector<uint8_t> buf((size_t)kChunk);
    for (uint32_t k = 0; k < e.n_planes; ++k) {
        const RadFilePlane& p = f.plane(e, (int)k);
        for (int64_t off = 0; off < (int64_t)p.bytes; off += kChunk) {
            const int64_t n = std::min(kChunk, (int64_t)p.bytes - off);
            RAD_TRY(f.read_at(buf.data(), n, p.offset + off));
            h.update(buf.data(), (size_t)n);
        }
    }
    uint8_t dig[32];
    h.finish(dig);
    *hex_out = sha256_to_hex(dig);
    return RAD_OK;
}

struct GraftJob {
    RadWriter::Weight weight;
    const RadFileEntry* base_entry = nullptr;  /* verbatim copy from base container */
    const CkptWeight*   ckpt_w     = nullptr;  /* from draft_ck or bf16_head_ck */
    const CompiledRule* rule       = nullptr;  /* non-null -> quantise_weight */
    bool                widen_f32  = false;    /* plain BF16/F16/F32 norm stored as F32 */
    int64_t             index      = -1;
};

int run_graft(const GraftArgs& a) {
    if (!a.plan_only) {
        struct stat st{};
        if (::lstat(a.out_path.c_str(), &st) == 0 || errno != ENOENT) {
            RAD_ERR("%s: output path already exists (refusing to overwrite)", a.out_path.c_str());
            return RAD_E_INVAL;
        }
    }
    if (a.head_mode == HeadMode::Shared && !a.bf16_head_dir.empty()) {
        RAD_ERR("rad-graft-dflash2: --head shared cannot be combined with --bf16-head");
        return RAD_E_INVAL;
    }

    /* 1. Open base container (.omni slice or plain .rad). */
    OmniFile omni;
    RadFile base;
    if (omni_file_is_magic(a.base_path)) {
        std::string err;
        RAD_TRY(omni.open(a.base_path, /*verify_all_sections=*/false, &err));
        const OmniSectionInfo* ws = omni.weights_section();
        if (!ws) {
            RAD_ERR("%s: .omni container has no WEIGHTS section", a.base_path.c_str());
            return RAD_E_FORMAT;
        }
        RAD_INFO("rad-graft-dflash2: opened .omni WEIGHTS slice (offset=%llu, size=%llu)",
                 (unsigned long long)ws->offset, (unsigned long long)ws->size);
        RAD_TRY(base.open_slice(a.base_path.c_str(), (int64_t)ws->offset, (int64_t)ws->size));
    } else {
        RAD_TRY(base.open(a.base_path.c_str()));
    }

    if (!a.replace_dflash) {
        for (int64_t i = 0; i < base.entry_count(); ++i) {
            const std::string ename = base.str(base.entry(i).name);
            if (ename.starts_with("dflash.")) {
                RAD_ERR("rad-graft-dflash2: base already contains '%s' "
                        "(pass --replace-dflash to strip and replace an existing DFlash drafter)",
                        ename.c_str());
                return RAD_E_INVAL;
            }
        }
    }

    const RadFileHeader& h = base.header();
    const std::string arch = base.str(h.arch_id);
    const std::string quant = base.str(h.quant);
    const std::string mname = base.str(h.model_name);

    /* 2. Open DFlash2 draft safetensors directory under "draft." namespace. */
    Checkpoint draft_ck;
    RAD_TRY(draft_ck.add_draft(a.draft_dir, "draft."));
    const MetaOwn& dmeta = draft_ck.meta();
    const char* da = dmeta.get("draft.architectures");
    if (!da || !std::strstr(da, "DFlash2")) {
        RAD_ERR("%s: draft.architectures '%s' is not a DFlash2 drafter",
                a.draft_dir.c_str(), da ? da : "");
        return RAD_E_UNSUPPORTED;
    }
    std::string mask_emb_found;
    RAD_TRY(detect_draft_mask_embedding(a.draft_dir, draft_ck, &mask_emb_found));

    /* 3. Load plugins (includes quantizers from $HOME/quantizers) and parse optional recipe. */
    LoadedPlugins plugins;
    RAD_TRY(rad_tools_load_plugins(a.home, a.hierarchy, arch, quant, &plugins));
    Registry& reg = plugins.registry ? *plugins.registry : rad_tools_registry();

    Recipe recipe;
    if (!a.recipe_path.empty()) {
        std::ifstream ifs(a.recipe_path);
        if (!ifs) {
            RAD_ERR("rad-graft-dflash2: cannot open recipe '%s'", a.recipe_path.c_str());
            return RAD_E_IO;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        std::string why;
        RAD_TRY(recipe.add_text(oss.str(), a.recipe_path, &why));
    }

    /* 4. Resolve --head mode (ZERO double-quantization from i8/KTQ output.weight, and reject
     *    shortlisted/permuted or encoding-incompatible base draft heads!). */
    ContainerMeta base_cm(base);
    bool recipe_head_checked = false;
    bool has_recipe_head_enc = false;
    RadEncoding recipe_head_enc{};
    auto ensure_recipe_head_enc = [&]() -> int {
        if (recipe_head_checked) return RAD_OK;
        recipe_head_checked = true;
        if (const RecipeRule* rr = recipe.match("dflash.draft_head.weight")) {
            CompiledRule cr;
            std::string why;
            if (cr.build(*rr, reg, &why) != RAD_OK) {
                RAD_ERR("rad-graft-dflash2: dflash.draft_head.weight: %s", why.c_str());
                return RAD_E_INVAL;
            }
            RadQuantWeight qw{};
            qw.name = "dflash.draft_head.weight";
            qw.rank = 2;
            qw.shape[0] = base_cm.meta.n_vocab;
            qw.shape[1] = base_cm.meta.n_embd;
            qw.rows = base_cm.meta.n_vocab;
            qw.cols = base_cm.meta.n_embd;
            qw.layer = -1;
            qw.expert = -1;
            const int qrc = cr.q->encoding(cr.params.data(), (int)cr.params.size(), &qw,
                                           &recipe_head_enc);
            if (qrc != RAD_OK) {
                RAD_ERR("rad-graft-dflash2: quantizer '%s' refused recipe rule for "
                        "dflash.draft_head.weight (%d)", cr.q->name, qrc);
                return qrc;
            }
            has_recipe_head_enc = true;
        }
        return RAD_OK;
    };

    const RadFileEntry* raw_head_entry = nullptr;
    const char* raw_head_src_name = nullptr;
    RadEncoding raw_head_enc{};
    std::string base_head_skip_reason;
    std::string recipe_mismatch_err;
    int recipe_head_rc = RAD_OK;

    auto set_skip = [&](std::string reason) {
        if (recipe_mismatch_err.empty()) base_head_skip_reason = std::move(reason);
    };

    auto inspect_base_head = [&](const char* src_name, const char* shortlist_name) {
        const RadFileEntry* e = base.find(src_name);
        if (!e) return false;
        if (base.find(shortlist_name) != nullptr) {
            set_skip(fmt("%s rejected: shortlisted %s present", src_name, shortlist_name));
            return false;
        }
        if (e->rank != 2 || e->shape[0] != base_cm.meta.n_vocab ||
            e->shape[1] != base_cm.meta.n_embd) {
            set_skip(fmt("%s shape [%lld, %lld] != [%lld, %lld]",
                         src_name,
                         e->rank >= 1 ? (long long)e->shape[0] : 0LL,
                         e->rank >= 2 ? (long long)e->shape[1] : 0LL,
                         (long long)base_cm.meta.n_vocab,
                         (long long)base_cm.meta.n_embd));
            return false;
        }
        const RadEncoding enc = base.encoding(*e);
        if (!draft_head_enc_matches_mode(enc, a.head_mode)) {
            set_skip(fmt("%s has incompatible encoding '%s' for --head %s",
                         src_name, enc_str(enc).c_str(), head_mode_name(a.head_mode)));
            return false;
        }
        const int rrc = ensure_recipe_head_enc();
        if (rrc != RAD_OK) {
            recipe_head_rc = rrc;
            return false;
        }
        if (has_recipe_head_enc && !rad_enc_equal(&enc, &recipe_head_enc)) {
            recipe_mismatch_err = fmt(
                "base '%s' has encoding '%s', which does not match recipe rule '%s' for "
                "dflash.draft_head.weight (pass --bf16-head to re-quantize from BF16, "
                "--head shared, or update the recipe)",
                src_name, enc_str(enc).c_str(), enc_str(recipe_head_enc).c_str());
            base_head_skip_reason = recipe_mismatch_err;
            return false;
        }
        recipe_mismatch_err.clear();
        raw_head_entry = e;
        raw_head_src_name = src_name;
        raw_head_enc = enc;
        return true;
    };

    if (a.head_mode != HeadMode::Shared && a.bf16_head_dir.empty()) {
        bool found = false;
        if (a.replace_dflash)
            found = inspect_base_head("dflash.draft_head.weight", "dflash.draft_vocab.ids");
        if (recipe_head_rc != RAD_OK) return recipe_head_rc;
        if (!found)
            (void)inspect_base_head("mtp.draft_head.weight", "mtp.draft_vocab.ids");
        if (recipe_head_rc != RAD_OK) return recipe_head_rc;
    }

    Checkpoint bf16_head_ck;
    bool use_raw_head_copy = false;
    bool use_bf16_head_quant = false;
    if (a.head_mode == HeadMode::Shared) {
        RAD_INFO("rad-graft-dflash2: head mode = shared (w_thead, 0 MiB extra)");
    } else if (!a.bf16_head_dir.empty()) {
        RAD_TRY(bf16_head_ck.open(a.bf16_head_dir));
        use_bf16_head_quant = true;
        RAD_INFO("rad-graft-dflash2: head mode = %s (quantizing BF16 output.weight from %s)",
                 head_mode_name(a.head_mode), a.bf16_head_dir.c_str());
    } else if (raw_head_entry != nullptr) {
        use_raw_head_copy = true;
        RAD_INFO("rad-graft-dflash2: head mode = %s (raw copy candidate from full-vocab base "
                 "%s [%s]; zero double-quantization)",
                 head_mode_name(a.head_mode), raw_head_src_name, enc_str(raw_head_enc).c_str());
    } else if (a.head_mode == HeadMode::U2 || a.head_mode == HeadMode::I8) {
        if (!recipe_mismatch_err.empty()) {
            RAD_ERR("rad-graft-dflash2: %s", recipe_mismatch_err.c_str());
            return RAD_E_DTYPE;
        }
        RAD_ERR("rad-graft-dflash2: --head %s requested, but base has no compatible full-vocab "
                "unpermuted draft head (%s) and --bf16-head was not provided (refusing to "
                "double-quantize i8/KTQ output.weight or copy an incompatible/shortlisted table)",
                head_mode_name(a.head_mode),
                base_head_skip_reason.empty() ? "absent" : base_head_skip_reason.c_str());
        return RAD_E_UNSUPPORTED;
    } else if (!recipe_mismatch_err.empty()) {
        RAD_INFO("rad-graft-dflash2: head mode = auto (base draft head mismatches recipe rule; "
                 "will fail closed if arch declares dflash.draft_head.weight, or strip if arch "
                 "uses shared target head)");
    } else {
        if (!base_head_skip_reason.empty())
            RAD_WARN("rad-graft-dflash2: ignoring base draft head (%s)",
                     base_head_skip_reason.c_str());
        RAD_INFO("rad-graft-dflash2: head mode = auto -> shared (%s)",
                 base_head_skip_reason.empty() ? "no full-vocab base draft head"
                                               : base_head_skip_reason.c_str());
    }

    /* 5. Build merged metadata (strip mtp.* when --strip-mtp; strip dflash.* when
     *    --replace-dflash; replace draft.* with draft_ck). */
    MetaOwn meta;
    meta.arch = arch;
    meta.quant = quant;
    meta.name = mname;
    meta.m = base_cm.meta;
    meta.keys.clear();
    meta.vals.clear();
    for (int64_t i = 0; i < base.meta_count(); ++i) {
        const RadFileKV& kv = base.meta_at(i);
        const char* k = base.str(kv.key);
        if (a.strip_mtp && is_mtp_meta(k)) continue;
        if (a.replace_dflash && is_dflash_meta(k)) continue;
        if (is_draft_meta(k)) continue;
        meta.kv(k, meta_value_str(base, kv));
    }
    for (size_t i = 0; i < dmeta.keys.size(); ++i) {
        if (!is_draft_meta(dmeta.keys[i])) continue;
        if (!a.tap_mode.empty() &&
            (dmeta.keys[i] == "draft.dflash_config.tap_mode" ||
             dmeta.keys[i] == "draft.tap_mode"))
            continue;
        meta.kv(dmeta.keys[i], dmeta.vals[i]);
    }
    if (!a.tap_mode.empty())
        meta.kv("draft.dflash_config.tap_mode", a.tap_mode);
    meta.finish();

    RadArchProbe probe{};
    RAD_TRY(rad_tools_probe(plugins, meta.m, &probe));
    if (probe.draft_depth <= 0) {
        RAD_ERR("rad-graft-dflash2: architecture plugin probe reported draft_depth=%d for grafted "
                "DFlash2 metadata", probe.draft_depth);
        return RAD_E_FORMAT;
    }

    /* 6. Declare grafted program at full trained depth to discover canonical dflash.* weights. */
    RadBuildCtx ctx{};
    ctx.world_size = 1;
    ctx.max_tok = 2048;
    ctx.max_seqs = 1;
    ctx.max_ctx = meta.m.n_ctx_train > 0 ? std::min<int64_t>(meta.m.n_ctx_train, 8192) : 8192;
    ctx.max_spec = probe.draft_depth;
    ctx.scope = "";
    if (probe.enc_merge > 0 && *base.get_s("radiance.encoder", ""))
        ctx.max_enc_patches = 1024 - (1024 % probe.enc_merge);

    const auto stored = rad_container_sources(base);
    std::map<std::string, CkptWeight> draft_weights;
    std::map<std::string, std::unique_ptr<CompiledRule>> draft_rules;
    std::map<std::string, RadEncoding> draft_encs;
    CkptWeight bf16_head_cw;
    CompiledRule bf16_head_rule;
    RadEncoding bf16_head_enc{};
    bool bf16_head_resolved = false;
    int provide_head_rc = RAD_OK;
    std::string provide_head_err;

    auto make_qw = [](const std::string& wname, const CkptWeight& cw, int32_t layer,
                      int32_t expert) {
        RadQuantWeight qw{};
        qw.name = wname.c_str();
        qw.rank = cw.rank;
        std::copy_n(cw.shape, RAD_MAX_RANK, qw.shape);
        qw.rows = cw.rows;
        qw.cols = cw.cols;
        qw.layer = layer;
        qw.expert = expert;
        return qw;
    };

    auto fail_head = [&](int rc, std::string msg) -> int {
        if (provide_head_rc == RAD_OK) {
            provide_head_rc = rc;
            provide_head_err = std::move(msg);
        }
        return rc;
    };

    auto provide = [&](const std::string& name, const Program& p, WeightSource* ws) -> int {
        if (a.strip_mtp && name.starts_with("mtp.")) return RAD_E_NOTFOUND;
        if (name == "dflash.draft_head.weight") {
            if (use_raw_head_copy) {
                ws->enc = raw_head_enc;
                ws->rank = raw_head_entry->rank;
                std::copy_n(raw_head_entry->shape, RAD_MAX_RANK, ws->shape);
                return RAD_OK;
            }
            if (use_bf16_head_quant) {
                if (!bf16_head_resolved) {
                    std::string why;
                    /* Resolve target checkpoint's BF16 lm_head via canonical "output.weight"
                     * (which is already name-mapped before DFlash2 declare). */
                    const int rrc = ckpt_resolve(bf16_head_ck, p, "output.weight", false,
                                                 &bf16_head_cw, &why);
                    if (rrc != RAD_OK)
                        return fail_head(rrc, fmt("--bf16-head '%s': %s",
                                                  a.bf16_head_dir.c_str(), why.c_str()));
                    const RadEncoding bf16 = rad_enc_plain(RAD_BF16);
                    if (!bf16_head_cw.trivial || !rad_enc_equal(&bf16_head_cw.enc, &bf16)) {
                        return fail_head(RAD_E_DTYPE,
                                         fmt("--bf16-head '%s' output.weight is not plain BF16",
                                             a.bf16_head_dir.c_str()));
                    }
                    if (bf16_head_cw.rank != 2 ||
                        bf16_head_cw.shape[0] != base_cm.meta.n_vocab ||
                        bf16_head_cw.shape[1] != base_cm.meta.n_embd) {
                        return fail_head(
                            RAD_E_SHAPE,
                            fmt("--bf16-head shape [%lld, %lld] != [%lld, %lld]",
                                (long long)bf16_head_cw.shape[0],
                                (long long)bf16_head_cw.shape[1],
                                (long long)base_cm.meta.n_vocab,
                                (long long)base_cm.meta.n_embd));
                    }
                    const RecipeRule* rr = recipe.match(name);
                    if (!rr) {
                        return fail_head(
                            RAD_E_INVAL,
                            "--bf16-head requires a recipe rule for dflash.draft_head.weight");
                    }
                    if (bf16_head_rule.build(*rr, reg, &why) != RAD_OK) {
                        return fail_head(RAD_E_INVAL, why);
                    }
                    RadQuantWeight qw = make_qw(name, bf16_head_cw, -1, -1);
                    const int rc = bf16_head_rule.q->encoding(
                        bf16_head_rule.params.data(), (int)bf16_head_rule.params.size(), &qw,
                        &bf16_head_enc);
                    if (rc != RAD_OK) {
                        return fail_head(rc, fmt("quantizer '%s' refused dflash.draft_head.weight (%d)",
                                                 bf16_head_rule.q->name, rc));
                    }
                    if (!draft_head_enc_matches_mode(bf16_head_enc, a.head_mode)) {
                        return fail_head(
                            RAD_E_DTYPE,
                            fmt("recipe rule for dflash.draft_head.weight yields '%s', which is "
                                "incompatible with --head %s",
                                enc_str(bf16_head_enc).c_str(), head_mode_name(a.head_mode)));
                    }
                    bf16_head_resolved = true;
                }
                ws->enc = bf16_head_enc;
                ws->rank = bf16_head_cw.rank;
                std::copy_n(bf16_head_cw.shape, RAD_MAX_RANK, ws->shape);
                return RAD_OK;
            }
            if (!recipe_mismatch_err.empty())
                return fail_head(RAD_E_DTYPE, recipe_mismatch_err);
            return RAD_E_NOTFOUND;
        }
        if (!name.starts_with("dflash.")) return stored(name, p, ws);

        auto it = draft_weights.find(name);
        if (it == draft_weights.end()) {
            CkptWeight cw;
            std::string why;
            const int rc = ckpt_resolve(draft_ck, p, name, false, &cw, &why);
            if (rc < 0) {
                RAD_ERR("rad-graft-dflash2: %s: %s", name.c_str(), why.c_str());
                return rc;
            }
            RadEncoding enc = cw.enc;
            if (const RecipeRule* rr = recipe.match(name)) {
                auto cr = std::make_unique<CompiledRule>();
                if (cr->build(*rr, reg, &why) != RAD_OK) {
                    RAD_ERR("rad-graft-dflash2: %s: %s", name.c_str(), why.c_str());
                    return RAD_E_INVAL;
                }
                RadQuantWeight qw = make_qw(name, cw, -1, -1);
                const int qrc = cr->q->encoding(cr->params.data(), (int)cr->params.size(), &qw, &enc);
                if (qrc != RAD_OK) {
                    RAD_ERR("rad-graft-dflash2: quantizer '%s' refused '%s' (%d)",
                            cr->q->name, name.c_str(), qrc);
                    return qrc;
                }
                draft_rules.emplace(name, std::move(cr));
            }
            draft_encs.emplace(name, enc);
            it = draft_weights.emplace(name, std::move(cw)).first;
        }
        ws->enc = draft_encs.at(name);
        ws->rank = it->second.rank;
        std::copy_n(it->second.shape, RAD_MAX_RANK, ws->shape);
        return RAD_OK;
    };

    auto dead_ops = [](const Program& p) {
        size_t n = 0;
        for (size_t i = 1; i < p.ops.size(); ++i) {
            if (p.ops[i].lora_declined || p.ops[i].optional_declined) continue;
            bool any = false;
            for (const Band& bd : p.ops[i].bands)
                for (int d = 0; d < RAD_N_DOMAINS && !any; ++d)
                    if (bd.dom[d]) any = true;
            if (!any) ++n;
        }
        return n;
    };

    Program prog;
    const int decl_rc = rad_tools_declare(plugins, meta.m, ctx, &prog, {}, nullptr, provide, false);
    if (provide_head_rc != RAD_OK) {
        RAD_ERR("rad-graft-dflash2: %s", provide_head_err.c_str());
        return provide_head_rc;
    }
    RAD_TRY(decl_rc);
    if (const size_t dead = dead_ops(prog)) {
        RAD_ERR("rad-graft-dflash2: %zu declared op(s) resolved to no kernel in any domain", dead);
        for (const auto& m : prog.misses) RAD_ERR("    %s", m.line().c_str());
        return RAD_E_UNSUPPORTED;
    }
    if (prog.drafter.kind != RAD_DRAFT_BLOCK) {
        RAD_ERR("rad-graft-dflash2: declared program did not register a RAD_DRAFT_BLOCK drafter");
        return RAD_E_FORMAT;
    }
    if (!mask_emb_found.empty()) {
        bool arch_declares_mask_emb = false;
        for (size_t i = 1; i < prog.weights.size(); ++i) {
            if (prog.weights[i].source == "dflash.mask_embedding") {
                arch_declares_mask_emb = true;
                break;
            }
        }
        if (!arch_declares_mask_emb) {
            RAD_ERR("rad-graft-dflash2: drafter '%s' contains a learned mask embedding (%s), "
                    "but arch '%s' did not declare 'dflash.mask_embedding' (rad_block_dflash2 "
                    "does not yet support learned mask_embedding drafters and would silently "
                    "substitute target token_embd[mask_token_id])",
                    a.draft_dir.c_str(), mask_emb_found.c_str(), arch.c_str());
            return RAD_E_UNSUPPORTED;
        }
    }
    {
        bool has_dh = false;
        for (size_t i = 1; i < prog.weights.size(); ++i)
            if (prog.weights[i].source == "dflash.draft_head.weight") { has_dh = true; break; }
        const bool explicit_head =
            a.head_mode == HeadMode::U2 || a.head_mode == HeadMode::I8 || !a.bf16_head_dir.empty();
        if ((use_raw_head_copy || use_bf16_head_quant) && !has_dh) {
            if (explicit_head) {
                RAD_ERR("rad-graft-dflash2: dedicated draft head was explicitly requested, "
                        "but plugin did not declare dflash.draft_head.weight");
                return RAD_E_FORMAT;
            }
            RAD_INFO("rad-graft-dflash2: plugin uses shared target head (did not declare "
                     "dflash.draft_head.weight); skipping/stripping base draft head");
            use_raw_head_copy = false;
        }
    }

    /* 7. Build weight copy/quantize job list. */
    std::vector<GraftJob> jobs;
    std::map<std::string, bool> seen_names;
    int64_t stripped_mtp_weights = 0;
    int64_t stripped_dflash_weights = 0;
    for (int64_t i = 0; i < base.entry_count(); ++i) {
        const RadFileEntry& e = base.entry(i);
        const std::string ename = base.str(e.name);
        if (ename.starts_with("dflash.")) {
            if (a.replace_dflash) {
                ++stripped_dflash_weights;
                continue;
            }
            RAD_ERR("rad-graft-dflash2: base already contains '%s' "
                    "(pass --replace-dflash to strip and replace an existing DFlash drafter)",
                    ename.c_str());
            return RAD_E_INVAL;
        }
        if (a.strip_mtp && ename.starts_with("mtp.")) {
            ++stripped_mtp_weights;
            continue;
        }
        RadWriter::Weight w{ ename, base.str(e.quantizer), base.str(e.options),
                             base.encoding(e), e.rank };
        std::copy_n(e.shape, RAD_MAX_RANK, w.shape);
        w.layer = e.layer; w.expert = e.expert; w.slot = e.slot;
        seen_names[ename] = true;
        jobs.push_back(GraftJob{ std::move(w), &e, nullptr, nullptr, false, -1 });
    }

    for (size_t i = 1; i < prog.weights.size(); ++i) {
        const WeightInfo& wi = prog.weights[i];
        const std::string& wname = wi.source;
        if (!wname.starts_with("dflash.")) continue;
        if (seen_names.count(wname)) continue;
        seen_names[wname] = true;

        if (wname == "dflash.draft_head.weight") {
            if (use_raw_head_copy) {
                RadWriter::Weight w{ wname, base.str(raw_head_entry->quantizer),
                                     base.str(raw_head_entry->options),
                                     raw_head_enc, raw_head_entry->rank };
                std::copy_n(raw_head_entry->shape, RAD_MAX_RANK, w.shape);
                w.layer = wi.decl.group.layer;
                w.expert = wi.decl.group.expert;
                w.slot = wi.decl.group.slot;
                jobs.push_back(GraftJob{ std::move(w), raw_head_entry, nullptr, nullptr, false, -1 });
            } else if (use_bf16_head_quant) {
                RadWriter::Weight w{ wname, bf16_head_rule.rule->quantizer,
                                     bf16_head_rule.rule->options_text(),
                                     bf16_head_enc, bf16_head_cw.rank };
                std::copy_n(bf16_head_cw.shape, RAD_MAX_RANK, w.shape);
                w.layer = wi.decl.group.layer;
                w.expert = wi.decl.group.expert;
                w.slot = wi.decl.group.slot;
                jobs.push_back(GraftJob{ std::move(w), nullptr, &bf16_head_cw,
                                         &bf16_head_rule, false, -1 });
            } else {
                RAD_ERR("rad-graft-dflash2: plugin '%s' declared dflash.draft_head.weight "
                        "(does not support --head shared), but no compatible draft head source "
                        "was resolved (pass --head auto with a full-vocab base draft head, or "
                        "provide --bf16-head with a recipe rule)",
                        arch.c_str());
                return RAD_E_NOTFOUND;
            }
            continue;
        }

        const auto wit = draft_weights.find(wname);
        if (wit == draft_weights.end()) {
            RAD_ERR("rad-graft-dflash2: missing resolved draft weight '%s'", wname.c_str());
            return RAD_E_NOTFOUND;
        }
        const CkptWeight& cw = wit->second;
        const auto rit = draft_rules.find(wname);
        if (rit != draft_rules.end()) {
            const CompiledRule* cr = rit->second.get();
            RadWriter::Weight w{ wname, cr->rule->quantizer, cr->rule->options_text(),
                                 draft_encs.at(wname), cw.rank };
            std::copy_n(cw.shape, RAD_MAX_RANK, w.shape);
            w.layer = wi.decl.group.layer;
            w.expert = wi.decl.group.expert;
            w.slot = wi.decl.group.slot;
            jobs.push_back(GraftJob{ std::move(w), nullptr, &cw, cr, false, -1 });
        } else {
            const bool want_f32 = (wi.decl.dtype == RAD_F32 &&
                                   cw.enc.plane[0].dtype != RAD_F32);
            RadEncoding store_enc = want_f32 ? rad_enc_plain(RAD_F32) : cw.enc;
            RadWriter::Weight w{ wname, "", "", store_enc, cw.rank };
            std::copy_n(cw.shape, RAD_MAX_RANK, w.shape);
            w.layer = wi.decl.group.layer;
            w.expert = wi.decl.group.expert;
            w.slot = wi.decl.group.slot;
            jobs.push_back(GraftJob{ std::move(w), nullptr, &cw, nullptr, want_f32, -1 });
        }
    }

    const int64_t kept_base = base.entry_count() - stripped_mtp_weights - stripped_dflash_weights;
    const int64_t added_df = (int64_t)jobs.size() - kept_base;
    RAD_INFO("rad-graft-dflash2: base=%lld kept=%lld stripped_mtp=%lld stripped_dflash=%lld "
             "added_dflash=%lld",
             (long long)base.entry_count(), (long long)kept_base,
             (long long)stripped_mtp_weights, (long long)stripped_dflash_weights,
             (long long)added_df);
    if (a.plan_only) return RAD_OK;

    /* Record base output.weight checksum before writing for mandatory post-seal verification. */
    std::string base_head_sha;
    const RadFileEntry* base_head_e = base.find("output.weight");
    if (base_head_e) RAD_TRY(hash_entry(base, *base_head_e, &base_head_sha));

    std::sort(jobs.begin(), jobs.end(), [](const GraftJob& x, const GraftJob& y) {
        const auto k = [](const RadWriter::Weight& w) {
            return std::tie(w.layer, w.expert, w.slot, w.name);
        };
        return k(x.weight) < k(y.weight);
    });

    PendingOutput pending;
    RAD_TRY(pending.begin(a.out_path));
    RadWriter writer;
    RAD_TRY(writer.begin(pending.path.c_str()));
    writer.set_arch(meta.arch);
    writer.set_model_name(meta.name);
    writer.set_quant(meta.quant);
    writer.set_recipe(a.recipe_path.empty() ? base.str(h.recipe) : recipe.text());
    writer.set_created_by("rad-graft-dflash2");

    for (int64_t i = 0; i < base.meta_count(); ++i) {
        const RadFileKV& kv = base.meta_at(i);
        const char* k = base.str(kv.key);
        if (a.strip_mtp && is_mtp_meta(k)) continue;
        if (a.replace_dflash && is_dflash_meta(k)) continue;
        if (is_draft_meta(k)) continue;
        if (kv.type == RAD_P_INT) writer.meta_i(k, kv.v.i);
        else if (kv.type == RAD_KV_F64) writer.meta_f(k, kv.v.f);
        else writer.meta_s(k, base.str(kv.v.s));
    }
    for (size_t i = 0; i < dmeta.keys.size(); ++i) {
        if (!is_draft_meta(dmeta.keys[i])) continue;
        if (!a.tap_mode.empty() &&
            (dmeta.keys[i] == "draft.dflash_config.tap_mode" ||
             dmeta.keys[i] == "draft.tap_mode"))
            continue;
        writer.meta_s(dmeta.keys[i], dmeta.vals[i]);
    }
    if (!a.tap_mode.empty())
        writer.meta_s("draft.dflash_config.tap_mode", a.tap_mode);
    for (int64_t i = 0; i < base.profile_count(); ++i) {
        const RadFileProfile& p = base.profile()[i];
        writer.add_profile(p.layer, p.expert, p.share);
    }
    RAD_TRY(copy_vocab(writer, base, false));
    RAD_TRY(copy_vocab(writer, base, true));

    for (GraftJob& job : jobs) {
        job.index = writer.add_weight(job.weight);
        if (job.index < 0) return (int)job.index;
    }
    RAD_TRY(writer.seal());

    constexpr int64_t kChunk = 4 << 20;
    std::vector<uint8_t> buf((size_t)kChunk);
    std::string why;
    for (const GraftJob& job : jobs) {
        if (job.base_entry) {
            for (uint32_t k = 0; k < job.base_entry->n_planes; ++k) {
                const RadFilePlane& p = base.plane(*job.base_entry, (int)k);
                if (writer.plane_bytes(job.index, (int)k) != (int64_t)p.bytes) {
                    RAD_ERR("rad-graft-dflash2: plane size mismatch copying '%s'",
                            job.weight.name.c_str());
                    return RAD_E_FORMAT;
                }
                for (int64_t off = 0; off < (int64_t)p.bytes; off += kChunk) {
                    const int64_t n = std::min(kChunk, (int64_t)p.bytes - off);
                    RAD_TRY(base.read_at(buf.data(), n, p.offset + off));
                    RAD_TRY(writer.write_plane(job.index, (int)k, off, buf.data(), n));
                }
                base.drop_range(p.offset, p.bytes);
            }
        } else if (job.rule && job.rule->q) {
            const CkptWeight& cw = *job.ckpt_w;
            RadQuantWeight qw = make_qw(job.weight.name, cw, job.weight.layer, job.weight.expert);
            QuantIo io;
            io.read = [&](int64_t r0, int64_t n, float* out, std::string* err) {
                return ckpt_rows_f32(cw, r0, n, out, err);
            };
            io.write = [&](int k, int64_t off, const void* data, int64_t bytes) {
                return writer.write_plane(job.index, k, off, data, bytes);
            };
            const int rc = quantise_weight(*job.rule->q, job.rule->params.data(),
                                           (int)job.rule->params.size(), qw, job.weight.enc,
                                           kQuantBandBytes, io, &why);
            if (rc != RAD_OK) {
                RAD_ERR("rad-graft-dflash2: quantising '%s' failed: %s",
                        job.weight.name.c_str(), why.c_str());
                return rc;
            }
        } else if (job.widen_f32) {
            const CkptWeight& cw = *job.ckpt_w;
            std::vector<float> tmp((size_t)(cw.rows * cw.cols));
            RAD_TRY(ckpt_rows_f32(cw, 0, cw.rows, tmp.data(), &why));
            RAD_TRY(writer.write_plane(job.index, 0, 0, tmp.data(),
                                       (int64_t)(tmp.size() * sizeof(float))));
        } else {
            const CkptWeight& cw = *job.ckpt_w;
            for (int k = 0; k < cw.enc.n_planes; ++k) {
                int64_t pr = 0, pc = 0;
                rad_enc_plane_dims(&cw.enc.plane[k], cw.rows, cw.cols, &pr, &pc);
                const int64_t rb = rad_enc_row_bytes(cw.enc.plane[k].dtype, pc);
                const int64_t step = std::max<int64_t>(1, kChunk / std::max<int64_t>(1, rb));
                for (int64_t r = 0; r < pr; r += step) {
                    const int64_t nr = std::min(step, pr - r);
                    buf.resize((size_t)std::max(kChunk, nr * rb));
                    RAD_TRY(ckpt_plane_rows(cw, k, r, nr, buf.data(), &why));
                    RAD_TRY(writer.write_plane(job.index, k, r * rb, buf.data(), nr * rb));
                }
            }
        }
    }
    RAD_TRY(writer.finish());

    /* 8. Mandatory Post-Seal Lint Gate:
     *    - Verify output.weight is byte-unchanged against base.
     *    - Verify plugin declare() succeeds at max_spec=0 (target-only load of MTP-stripped
     *      container), max_spec=7 (causal half-block), and max_spec=probe.draft_depth (15). */
    RadFile result;
    RAD_TRY(result.open(pending.path.c_str()));
    if (result.entry_count() != (int64_t)jobs.size()) {
        RAD_ERR("rad-graft-dflash2: post-seal entry count mismatch");
        return RAD_E_FORMAT;
    }
    if (base_head_e) {
        const RadFileEntry* out_head_e = result.find("output.weight");
        std::string out_head_sha;
        if (!out_head_e || hash_entry(result, *out_head_e, &out_head_sha) != RAD_OK ||
            out_head_sha != base_head_sha) {
            RAD_ERR("rad-graft-dflash2: post-seal output.weight checksum mismatch!");
            return RAD_E_FORMAT;
        }
    }
    ContainerMeta res_cm(result);
    const auto res_sources = rad_container_sources(result);
    auto meta_is_causal = [](const RadModelMeta& m) -> bool {
        const long long nc = rad_meta_geti(&m, "draft.sliding_window_non_causal", -1);
        if (nc >= 0) return nc == 0;
        const long long top = rad_meta_geti(&m, "draft.is_causal", LLONG_MIN);
        if (top != LLONG_MIN) return top != 0;
        return rad_meta_geti(&m, "draft.dflash_config.is_causal", 0) != 0;
    };
    std::vector<int> lint_specs = { 0 };
    if (meta_is_causal(res_cm.meta)) {
        for (int sub : { 3, 7 }) {
            if (sub < probe.draft_depth) lint_specs.push_back(sub);
        }
    }
    lint_specs.push_back(probe.draft_depth);
    const bool has_couple_ops =
        reg.schema("dflash_couple_propose") != nullptr &&
        reg.schema("mtp_couple_verify") != nullptr;
    for (int ms : lint_specs) {
        RadBuildCtx lctx = ctx;
        lctx.max_spec = ms;
        lctx.draft_coupling = (ms > 0 && has_couple_ops) ? 1 : 0;
        Program lprog;
        const int rc = rad_tools_declare(plugins, res_cm.meta, lctx, &lprog, {}, nullptr,
                                         res_sources, false);
        if (rc != RAD_OK) {
            RAD_ERR("rad-graft-dflash2: post-seal lint declare failed at max_spec=%d (%d)",
                    ms, rc);
            return rc;
        }
        if (const size_t dead = dead_ops(lprog)) {
            RAD_ERR("rad-graft-dflash2: post-seal lint at max_spec=%d has %zu dead op(s)", ms, dead);
            for (const auto& m : lprog.misses) RAD_ERR("    %s", m.line().c_str());
            return RAD_E_UNSUPPORTED;
        }
        const RadDraftKind want_dk = (ms > 0) ? RAD_DRAFT_BLOCK : RAD_DRAFT_NONE;
        if (lprog.drafter.kind != want_dk) {
            RAD_ERR("rad-graft-dflash2: post-seal lint at max_spec=%d expected drafter kind %d, "
                    "got %d", ms, (int)want_dk, (int)lprog.drafter.kind);
            return RAD_E_FORMAT;
        }
        for (size_t wi = 1; wi < lprog.weights.size(); ++wi) {
            const WeightInfo& w = lprog.weights[wi];
            if (w.alias_of || !w.source.starts_with("dflash.")) continue;
            if (!result.find(w.source.c_str())) {
                RAD_ERR("rad-graft-dflash2: post-seal lint at max_spec=%d missing declared "
                        "weight '%s' in output container",
                        ms, w.source.c_str());
                return RAD_E_NOTFOUND;
            }
        }
    }

    if (::link(pending.path.c_str(), a.out_path.c_str()) != 0) {
        RAD_ERR("%s: cannot publish grafted container: %s", a.out_path.c_str(),
                std::strerror(errno));
        return RAD_E_IO;
    }
    std::string lint_summary;
    for (size_t i = 0; i < lint_specs.size(); ++i) {
        if (i) lint_summary += '/';
        lint_summary += std::to_string(lint_specs[i]);
    }
    RAD_INFO("rad-graft-dflash2: verified (max_spec=%s, output.weight intact) and wrote %s",
             lint_summary.c_str(), a.out_path.c_str());
    return RAD_OK;
}

}  /* namespace */
}  /* namespace rad */

int main(int argc, char** argv) {
    using namespace rad;
    GraftArgs a;
    a.home = rad_home();
    a.hierarchy = rad_hierarchy_from_env();

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            usage();
            return 0;
        } else if (arg == "--draft") {
            a.draft_dir = rad_flag_value("rad-graft-dflash2", argc, argv, &i, "--draft");
        } else if (arg == "-o" || arg == "--output") {
            a.out_path = rad_flag_value("rad-graft-dflash2", argc, argv, &i, arg.c_str());
        } else if (arg == "--recipe") {
            a.recipe_path = rad_flag_value("rad-graft-dflash2", argc, argv, &i, "--recipe");
        } else if (arg == "--bf16-head") {
            a.bf16_head_dir = rad_flag_value("rad-graft-dflash2", argc, argv, &i, "--bf16-head");
        } else if (arg == "--tap-mode") {
            a.tap_mode = rad_flag_value("rad-graft-dflash2", argc, argv, &i, "--tap-mode");
            if (a.tap_mode.empty()) {
                RAD_ERR("rad-graft-dflash2: --tap-mode must not be empty");
                return 2;
            }
        } else if (arg == "--head") {
            const std::string v = rad_flag_value("rad-graft-dflash2", argc, argv, &i, "--head");
            if (v == "auto") a.head_mode = HeadMode::Auto;
            else if (v == "u2") a.head_mode = HeadMode::U2;
            else if (v == "i8") a.head_mode = HeadMode::I8;
            else if (v == "shared") a.head_mode = HeadMode::Shared;
            else {
                RAD_ERR("rad-graft-dflash2: unknown --head '%s' (expected auto|u2|i8|shared)",
                        v.c_str());
                return 2;
            }
        } else if (arg == "--strip-mtp") {
            a.strip_mtp = true;
        } else if (arg == "--replace-dflash") {
            a.replace_dflash = true;
        } else if (arg == "--plan-only") {
            a.plan_only = true;
        } else if (arg == "--home") {
            a.home = rad_flag_value("rad-graft-dflash2", argc, argv, &i, "--home");
        } else if (arg == "--kernels") {
            a.hierarchy = rad_split_list(
                rad_flag_value("rad-graft-dflash2", argc, argv, &i, "--kernels"));
        } else if (!arg.empty() && arg[0] != '-' && a.base_path.empty()) {
            a.base_path = arg;
        } else {
            RAD_ERR("rad-graft-dflash2: unknown argument '%s'", arg.c_str());
            usage();
            return 2;
        }
    }

    if (a.base_path.empty() || a.draft_dir.empty() || (!a.plan_only && a.out_path.empty())) {
        usage();
        return 2;
    }

    const int rc = run_graft(a);
    return rc == RAD_OK ? 0 : 1;
}

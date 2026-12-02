#ifndef LATENT0_FFI_H
#define LATENT0_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Latent0EmbeddingHandle Latent0EmbeddingHandle;
typedef struct Latent0LayaHandle Latent0LayaHandle;

/* Version & diagnostics (do NOT free returned pointers) */
const char *latent0_version(void);
const char *latent0_last_error(void);

/* Free any heap string returned via out_* parameters */
void latent0_string_free(char *s);

/* Verify an Ed25519-signed L0ART003 artifact file offline.
 * trusted_pk_hex may be NULL to verify self-consistency only.
 * Returns 0 on success and populates *out_header_json. */
int latent0_verify_artifact_json(
    const char *artifact_path,
    const char *trusted_pk_hex,
    char **out_header_json);

/* Offline compiled embedding engine (e.g. "BAAI/bge-small-en-v1.5") */
Latent0EmbeddingHandle *latent0_embedding_load(const char *model_id);
int latent0_embedding_dim(const Latent0EmbeddingHandle *handle);
int latent0_embedding_compute(
    const Latent0EmbeddingHandle *handle,
    const char *text,
    float *out_buf,
    size_t out_len);
void latent0_embedding_free(Latent0EmbeddingHandle *handle);

/* Offline compiled Laya System One decision engine (e.g. "convaiinnovations/laya") */
Latent0LayaHandle *latent0_laya_load(const char *model_id);
int latent0_laya_systemone_json(
    const Latent0LayaHandle *handle,
    const char *req_json,
    char **out_resp_json);
void latent0_laya_free(Latent0LayaHandle *handle);

#ifdef __cplusplus
}
#endif

#endif /* LATENT0_FFI_H */

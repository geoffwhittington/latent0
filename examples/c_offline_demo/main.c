#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "latent0.h"

static float dot(const float *a, const float *b, int n) {
    double acc = 0.0;
    for (int i = 0; i < n; i++) acc += (double)a[i] * (double)b[i];
    return (float)acc;
}

int main(void) {
    printf("Latent0 C Offline Demo: %s\n", latent0_version());

    /* 1. Verify signed L0ART003 artifact completely offline */
    char *hdr_json = NULL;
    int rc = latent0_verify_artifact_json("results/phase6_media/bge_small_v3.l0art", NULL, &hdr_json);
    if (rc != 0) {
        fprintf(stderr, "Artifact verify failed (%d): %s\n", rc, latent0_last_error());
        return 1;
    }
    printf("Verified L0ART003 header (%zu bytes)\n", strlen(hdr_json));
    latent0_string_free(hdr_json);

    /* 2. Run real offline BAAI/bge-small-en-v1.5 embeddings via C ABI */
    Latent0EmbeddingHandle *emb = latent0_embedding_load("BAAI/bge-small-en-v1.5");
    if (!emb) {
        fprintf(stderr, "Embedding load failed: %s\n", latent0_last_error());
        return 1;
    }
    int dim = latent0_embedding_dim(emb);
    float *v_q = (float *)calloc((size_t)dim, sizeof(float));
    float *v_pos = (float *)calloc((size_t)dim, sizeof(float));
    float *v_neg = (float *)calloc((size_t)dim, sizeof(float));

    if (latent0_embedding_compute(emb, "What is the capital of France?", v_q, (size_t)dim) != dim ||
        latent0_embedding_compute(emb, "Paris is the capital city of France.", v_pos, (size_t)dim) != dim ||
        latent0_embedding_compute(emb, "Bananas are yellow tropical fruits.", v_neg, (size_t)dim) != dim) {
        fprintf(stderr, "Embedding compute failed: %s\n", latent0_last_error());
        return 1;
    }
    float cos_pos = dot(v_q, v_pos, dim);
    float cos_neg = dot(v_q, v_neg, dim);
    printf("C Offline Embeddings (dim=%d): cos(query, Paris)=%.4f | cos(query, Bananas)=%.4f\n",
           dim, cos_pos, cos_neg);
    free(v_q);
    free(v_pos);
    free(v_neg);
    latent0_embedding_free(emb);

    if (!(cos_pos > 0.70f && cos_pos > cos_neg + 0.25f)) {
        fprintf(stderr, "Unexpected embedding similarity!\n");
        return 1;
    }
    printf("C Offline Demo PASSED (zero hosted network)!\n");
    return 0;
}

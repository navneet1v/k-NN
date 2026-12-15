/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.memoryoptsearch.faiss;

/**
 * How much of a FAISS index {@link FaissIndex#load(org.apache.lucene.store.IndexInput, FaissLoadMode)} reads.
 */
public enum FaissLoadMode {
    /**
     * Load everything needed to search the index: the HNSW graph offsets and the id mapping are read and kept on the heap.
     */
    FULL,
    /**
     * Load only what is needed to read the stored vectors by internal vector id (ordinal). The HNSW graph offsets and the id
     * mapping are skipped without being decoded, so loading reads and keeps almost nothing. An index loaded this way can't be
     * searched, and its vector values can't map ordinals to documents; callers must get the ordinal to document mapping from
     * elsewhere (for example, the flat vectors of the same segment).
     */
    VECTORS_ONLY
}

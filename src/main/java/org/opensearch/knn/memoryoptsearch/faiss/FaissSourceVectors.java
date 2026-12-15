/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.memoryoptsearch.faiss;

import lombok.experimental.UtilityClass;
import org.opensearch.knn.index.VectorDataType;
import org.opensearch.knn.memoryoptsearch.faiss.binary.FaissBinaryHnswIndex;
import org.opensearch.knn.memoryoptsearch.faiss.reconstruct.FaissQuantizerType;

/**
 * Decides whether the vectors stored in a FAISS index can be returned to the user in place of the flat vectors (.vec) of the
 * same segment, for example when deriving {@code _source}. Only float fields are supported:
 * <ul>
 *   <li>fp32 flat storage (no compression): the vectors are exactly the indexed values;</li>
 *   <li>fp16 scalar quantizer storage (2x compression): the vectors are the indexed values rounded to fp16, about 3
 *       significant decimal digits.</li>
 * </ul>
 */
@UtilityClass
public class FaissSourceVectors {

    /**
     * Returns true if the vectors of {@code faissIndex} can be returned for a field of type {@code vectorDataType}: a
     * {@link VectorDataType#FLOAT} field with fp32 flat storage, or with fp16 scalar quantizer storage (2x compression). Any
     * other storage (bf16, other scalar quantizers, skipped storage, IVF, PQ, ...) and other data types are not supported.
     */
    public static boolean isSupported(final FaissIndex faissIndex, final VectorDataType vectorDataType) {
        if (vectorDataType != VectorDataType.FLOAT) {
            return false;
        }
        final FaissIndex storage = flatStorage(faissIndex);
        return storage instanceof FaissIndexFloatFlat
            || (storage instanceof FaissIndexScalarQuantizedFlat sq && sq.getQuantizerType() == FaissQuantizerType.QT_FP16);
    }

    /**
     * Returns the flat storage holding the vectors of {@code faissIndex}, or null if it isn't an id map over an HNSW index.
     */
    static FaissIndex flatStorage(final FaissIndex faissIndex) {
        if (!(faissIndex instanceof FaissIdMapIndex idMapIndex)) {
            return null;
        }
        final FaissIndex nested = idMapIndex.getNestedIndex();
        if (nested instanceof AbstractFaissHNSWIndex hnswIndex) {
            return hnswIndex.getFlatVectors();
        }
        if (nested instanceof FaissBinaryHnswIndex binaryHnswIndex) {
            return binaryHnswIndex.getStorage();
        }
        return null;
    }
}

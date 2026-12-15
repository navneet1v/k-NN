/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.codec.derivedsource;

import lombok.Builder;
import org.apache.lucene.index.FieldInfo;

/**
 * Light wrapper around {@link FieldInfo} that indicates whether the field is nested or not, and whether its vectors are read
 * from the native engine index instead of the flat vectors.
 *
 * @param fieldInfo             the vector field
 * @param isNested              whether the field is inside a nested field
 * @param useNativeIndexVectors whether to read the vectors from the native engine index when it supports it (see
 *                              {@link org.opensearch.knn.memoryoptsearch.faiss.FaissSourceVectors}), which is the case when
 *                              memory-optimized search applies to the field and so keeps that file in the page cache
 */
@Builder
public record DerivedFieldInfo(FieldInfo fieldInfo, boolean isNested, boolean useNativeIndexVectors) {

    public DerivedFieldInfo(FieldInfo fieldInfo, boolean isNested) {
        this(fieldInfo, isNested, false);
    }

    /**
     * @return name of the field
     */
    public String name() {
        return fieldInfo.name;
    }
}

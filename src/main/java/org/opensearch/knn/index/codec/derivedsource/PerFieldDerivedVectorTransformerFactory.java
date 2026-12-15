/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.codec.derivedsource;

import org.apache.lucene.index.FieldInfo;

public class PerFieldDerivedVectorTransformerFactory {

    /**
     * Create a {@link PerFieldDerivedVectorTransformer} instance based on information in field info.
     *
     * @param fieldInfo FieldInfo for the field to create the injector for
     * @param derivedSourceReaders {@link DerivedSourceReaders} instance
     * @return PerFieldDerivedVectorInjector instance
     */
    public static PerFieldDerivedVectorTransformer create(
        FieldInfo fieldInfo,
        boolean isNested,
        DerivedSourceReaders derivedSourceReaders
    ) {
        return create(fieldInfo, isNested, derivedSourceReaders, false);
    }

    /**
     * Same as {@link #create(FieldInfo, boolean, DerivedSourceReaders)}, reading the vectors from the native engine index when
     * {@code useNativeIndexVectors} is set and the index supports it.
     */
    public static PerFieldDerivedVectorTransformer create(
        FieldInfo fieldInfo,
        boolean isNested,
        DerivedSourceReaders derivedSourceReaders,
        boolean useNativeIndexVectors
    ) {
        // Nested case
        if (isNested) {
            return new NestedPerFieldDerivedVectorTransformer(fieldInfo, derivedSourceReaders, useNativeIndexVectors);
        }

        // Non-nested case
        return new RootPerFieldDerivedVectorTransformer(fieldInfo, derivedSourceReaders, useNativeIndexVectors);
    }

}

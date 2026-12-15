/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.memoryoptsearch.faiss;

import lombok.SneakyThrows;
import org.apache.lucene.index.ByteVectorValues;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.VectorEncoding;
import org.apache.lucene.store.IndexInput;
import org.opensearch.knn.KNNTestCase;
import org.opensearch.knn.index.VectorDataType;

import static org.opensearch.knn.memoryoptsearch.FaissHNSWTests.loadHnswBinary;

public class FaissVectorsOnlyLoadTests extends KNNTestCase {
    private static final String DIR = "data/memoryoptsearch/";
    private static final String FP32_CAGRA = DIR + "faiss_cagra_flat_float_300_vectors_768_dims.bin";
    private static final String FP32_CAGRA_MULTILAYER = DIR + "faiss_cagra2_multilayer_flat_float_300_vectors_768_dims.bin";
    private static final String FP16 = DIR + "faiss_cagra2_flat_fp16_300_vectors_768_dims.bin";
    private static final String BF16 = DIR + "faiss_cagra2_flat_bf16_300_vectors_768_dims.bin";
    private static final String BYTE = DIR + "faiss_cagra2_flat_byte_300_vectors_768_dims.bin";
    private static final String BINARY = DIR + "faiss_cagra2_flat_binary_300_vectors_768_dims.bin";

    public void testVectorsOnlyLoad_thenSameVectorsWithoutGraphOffsets() {
        for (final String path : new String[] { FP32_CAGRA, FP32_CAGRA_MULTILAYER, FP16, BF16, BYTE, BINARY }) {
            doTestVectorsOnlyLoad(path);
        }
    }

    public void testIsSupported_thenOnlyFloatFieldsWithFloat32OrFloat16Storage() {
        assertSupported(FP32_CAGRA, VectorDataType.FLOAT, true);
        assertSupported(FP32_CAGRA_MULTILAYER, VectorDataType.FLOAT, true);
        // 2x compression
        assertSupported(FP16, VectorDataType.FLOAT, true);
        assertSupported(BF16, VectorDataType.FLOAT, false);
        assertSupported(BYTE, VectorDataType.BYTE, false);
        assertSupported(BINARY, VectorDataType.BINARY, false);
        // Only float fields are supported
        assertSupported(FP32_CAGRA, VectorDataType.HALF_FLOAT, false);
        assertSupported(FP16, VectorDataType.HALF_FLOAT, false);
        assertSupported(FP32_CAGRA, null, false);
        assertFalse(FaissSourceVectors.isSupported(null, VectorDataType.FLOAT));
    }

    @SneakyThrows
    private static void assertSupported(final String path, final VectorDataType vectorDataType, final boolean expected) {
        final IndexInput input = loadHnswBinary(path);
        assertEquals(
            path + " " + vectorDataType,
            expected,
            FaissSourceVectors.isSupported(FaissIndex.load(input, FaissLoadMode.VECTORS_ONLY), vectorDataType)
        );
    }

    @SneakyThrows
    private static void doTestVectorsOnlyLoad(final String path) {
        final IndexInput fullInput = loadHnswBinary(path);
        final FaissIndex full = FaissIndex.load(fullInput);
        final IndexInput vectorsOnlyInput = loadHnswBinary(path);
        final FaissIndex vectorsOnly = FaissIndex.load(vectorsOnlyInput, FaissLoadMode.VECTORS_ONLY);

        // Skipping must land exactly where decoding does.
        assertEquals(path, fullInput.getFilePointer(), vectorsOnlyInput.getFilePointer());
        assertEquals(path, FaissLoadMode.VECTORS_ONLY, vectorsOnly.getLoadMode());
        assertEquals(path, full.getTotalNumberOfVectors(), vectorsOnly.getTotalNumberOfVectors());

        // The graph offsets are decoded only by a full load.
        assertNotNull(path, hnsw(full).getOffsetsReader());
        assertNull(path, hnsw(vectorsOnly).getOffsetsReader());

        if (full.getVectorEncoding() == VectorEncoding.FLOAT32) {
            final FloatVectorValues expected = full.getFloatValues(fullInput.clone());
            final FloatVectorValues actual = vectorsOnly.getFloatValues(vectorsOnlyInput.clone());
            assertEquals(path, expected.size(), actual.size());
            for (int ord = 0; ord < expected.size(); ord++) {
                assertArrayEquals(path + " vector " + ord, expected.vectorValue(ord), actual.vectorValue(ord), 0.0f);
            }
        } else {
            final ByteVectorValues expected = full.getByteValues(fullInput.clone());
            final ByteVectorValues actual = vectorsOnly.getByteValues(vectorsOnlyInput.clone());
            assertEquals(path, expected.size(), actual.size());
            for (int ord = 0; ord < expected.size(); ord++) {
                assertArrayEquals(path + " vector " + ord, expected.vectorValue(ord), actual.vectorValue(ord));
            }
        }
    }

    private static FaissHNSW hnsw(final FaissIndex index) {
        assertTrue(index instanceof FaissIdMapIndex);
        return ((FaissHNSWProvider) ((FaissIdMapIndex) index).getNestedIndex()).getFaissHnsw();
    }
}

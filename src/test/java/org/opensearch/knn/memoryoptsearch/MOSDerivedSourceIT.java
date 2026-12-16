/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.memoryoptsearch;

import lombok.SneakyThrows;
import lombok.extern.log4j.Log4j2;
import org.apache.hc.core5.http.io.entity.EntityUtils;
import org.opensearch.client.Request;
import org.opensearch.client.Response;
import org.opensearch.common.settings.Settings;
import org.opensearch.common.xcontent.XContentFactory;
import org.opensearch.core.xcontent.MediaTypeRegistry;
import org.opensearch.core.xcontent.XContentBuilder;
import org.opensearch.knn.KNNRestTestCase;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.opensearch.knn.index.KNNSettings.KNN_DERIVED_SOURCE_ENABLED;
import static org.opensearch.knn.index.KNNSettings.KNN_INDEX;
import static org.opensearch.knn.index.KNNSettings.MEMORY_OPTIMIZED_KNN_SEARCH_MODE;

/**
 * Derived source for float fields stored in a FAISS index. The vectors put back in {@code _source} are read from the FAISS
 * file, with or without memory-optimized search: exactly the indexed values for fp32 storage (no compression), and the indexed
 * values rounded to fp16 for 2x compression. An fp16 {@code sq} encoder with {@code clip} enabled reads the flat vectors, which
 * hold the indexed values.
 */
@Log4j2
public class MOSDerivedSourceIT extends KNNRestTestCase {
    private static final String INDEX_NAME = "derived_source_mos_index";
    private static final String VECTOR_FIELD = "vector";
    private static final String NESTED_FIELD = "nested";
    private static final int DIMENSION = 16;
    private static final int NUM_DOCS = 60;

    public void testFloat32_withMemoryOptimizedSearch_thenOriginalVectors() {
        doTest("1x", true, false, false);
        doTest("1x", true, true, false);
    }

    public void testFloat32_withoutMemoryOptimizedSearch_thenOriginalVectors() {
        doTest("1x", false, false, false);
        doTest("1x", false, true, false);
    }

    public void testFloat16Compression_withMemoryOptimizedSearch_thenFloat16RoundedVectors() {
        doTest("2x", true, false, true);
        doTest("2x", true, true, true);
    }

    public void testFloat16Compression_withoutMemoryOptimizedSearch_thenFloat16RoundedVectors() {
        doTest("2x", false, false, true);
        doTest("2x", false, true, true);
    }

    public void testFloat16EncoderWithoutClip_withMemoryOptimizedSearch_thenFloat16RoundedVectors() {
        doTest(null, false, true, false, true);
        doTest(null, false, true, true, true);
    }

    public void testFloat16EncoderWithClip_withMemoryOptimizedSearch_thenOriginalVectors() {
        doTest(null, true, true, false, false);
        doTest(null, true, true, true, false);
    }

    private void doTest(
        final String compressionLevel,
        final boolean memoryOptimizedSearch,
        final boolean nested,
        final boolean expectFloat16Rounding
    ) {
        doTest(compressionLevel, null, memoryOptimizedSearch, nested, expectFloat16Rounding);
    }

    /**
     * Indexes {@link #NUM_DOCS} documents, some without a vector so that the segment is sparse, fetches {@code _source} of
     * every document and checks each vector against the indexed one, rounded to fp16 when {@code expectFloat16Rounding}.
     * A non-null {@code fp16Clip} maps the field with an explicit fp16 {@code sq} encoder with that {@code clip} value
     * instead of a compression level.
     */
    @SneakyThrows
    private void doTest(
        final String compressionLevel,
        final Boolean fp16Clip,
        final boolean memoryOptimizedSearch,
        final boolean nested,
        final boolean expectFloat16Rounding
    ) {
        log.info(
            "Derived source, compression={}, fp16_clip={}, memory_optimized_search={}, nested={}",
            compressionLevel,
            fp16Clip,
            memoryOptimizedSearch,
            nested
        );
        final Settings settings = Settings.builder()
            .put("number_of_shards", 1)
            .put("number_of_replicas", 0)
            .put(KNN_INDEX, true)
            .put(KNN_DERIVED_SOURCE_ENABLED, true)
            .put(MEMORY_OPTIMIZED_KNN_SEARCH_MODE, memoryOptimizedSearch)
            .build();
        createKnnIndex(INDEX_NAME, settings, mapping(compressionLevel, fp16Clip, nested));

        // Indexed vectors, by document id. Documents without a vector have no entry.
        final Map<String, List<float[]>> indexed = new HashMap<>();
        final Random random = new Random(42);
        for (int doc = 0; doc < NUM_DOCS; doc++) {
            final String id = Integer.toString(doc);
            final XContentBuilder builder = XContentFactory.jsonBuilder().startObject().field("id", id);
            if (doc % 4 != 3) {
                final List<float[]> vectors = new ArrayList<>();
                if (nested) {
                    builder.startArray(NESTED_FIELD);
                    for (int child = 0; child < 1 + doc % 3; child++) {
                        final float[] vector = randomVector(random);
                        vectors.add(vector);
                        builder.startObject().field(VECTOR_FIELD, vector).endObject();
                    }
                    builder.endArray();
                } else {
                    final float[] vector = randomVector(random);
                    vectors.add(vector);
                    builder.field(VECTOR_FIELD, vector);
                }
                indexed.put(id, vectors);
            }
            addKnnDoc(INDEX_NAME, id, builder.endObject().toString());
        }
        flushIndex(INDEX_NAME);
        refreshIndex(INDEX_NAME);

        final Map<String, Map<String, Object>> sources = fetchSources();
        assertEquals(NUM_DOCS, sources.size());
        for (int doc = 0; doc < NUM_DOCS; doc++) {
            final String id = Integer.toString(doc);
            final Map<String, Object> source = sources.get(id);
            assertNotNull("source of doc " + id, source);
            final List<float[]> expectedVectors = indexed.get(id);
            final List<float[]> actualVectors = vectorsOf(source, nested);
            if (expectedVectors == null) {
                assertTrue("doc " + id + " has no vector", actualVectors.isEmpty());
                continue;
            }
            assertEquals("number of vectors of doc " + id, expectedVectors.size(), actualVectors.size());
            for (int i = 0; i < expectedVectors.size(); i++) {
                final float[] expected = expectFloat16Rounding ? roundToFloat16(expectedVectors.get(i)) : expectedVectors.get(i);
                assertArrayEquals("vector " + i + " of doc " + id, expected, actualVectors.get(i), 0.0f);
            }
        }
        // A partial update rebuilds the document from its derived source, so the vectors must survive it.
        final String updatedId = "0";
        final Request update = new Request("POST", "/" + INDEX_NAME + "/_update/" + updatedId);
        update.setJsonEntity("{\"doc\": {\"id\": \"updated\"}}");
        assertOK(client().performRequest(update));
        flushIndex(INDEX_NAME);
        refreshIndex(INDEX_NAME);
        final Map<String, Object> updatedSource = getDocSource(updatedId);
        assertEquals("updated", updatedSource.get("id"));
        final List<float[]> expectedVectors = indexed.get(updatedId);
        final List<float[]> actualVectors = vectorsOf(updatedSource, nested);
        assertEquals(expectedVectors.size(), actualVectors.size());
        for (int i = 0; i < expectedVectors.size(); i++) {
            final float[] expected = expectFloat16Rounding ? roundToFloat16(expectedVectors.get(i)) : expectedVectors.get(i);
            assertArrayEquals("vector " + i + " of updated doc", expected, actualVectors.get(i), 0.0f);
        }

        // Reopening the index opens new segment readers, so a GET of every document derives its source from scratch.
        closeKNNIndex(INDEX_NAME);
        final Request open = new Request("POST", "/" + INDEX_NAME + "/_open");
        open.addParameter("wait_for_active_shards", "1");
        assertOK(client().performRequest(open));
        final Request health = new Request("GET", "/_cluster/health/" + INDEX_NAME);
        health.addParameter("wait_for_status", "green");
        assertOK(client().performRequest(health));
        for (int doc = 0; doc < NUM_DOCS; doc++) {
            final String id = Integer.toString(doc);
            final List<float[]> expected = indexed.get(id);
            final List<float[]> actual = vectorsOf(getDocSource(id), nested);
            if (expected == null) {
                assertTrue("doc " + id + " has no vector after reopen", actual.isEmpty());
                continue;
            }
            assertEquals("number of vectors of doc " + id + " after reopen", expected.size(), actual.size());
            for (int i = 0; i < expected.size(); i++) {
                final float[] expectedVector = expectFloat16Rounding ? roundToFloat16(expected.get(i)) : expected.get(i);
                assertArrayEquals("vector " + i + " of doc " + id + " after reopen", expectedVector, actual.get(i), 0.0f);
            }
        }
        deleteKNNIndex(INDEX_NAME);
    }

    @SneakyThrows
    @SuppressWarnings("unchecked")
    private Map<String, Object> getDocSource(final String id) {
        final Response response = client().performRequest(new Request("GET", "/" + INDEX_NAME + "/_doc/" + id));
        final Map<String, Object> body = createParser(
            MediaTypeRegistry.getDefaultMediaType().xContent(),
            EntityUtils.toString(response.getEntity())
        ).map();
        return (Map<String, Object>) body.get("_source");
    }

    @SneakyThrows
    private static String mapping(final String compressionLevel, final Boolean fp16Clip, final boolean nested) {
        final XContentBuilder builder = XContentFactory.jsonBuilder().startObject().startObject("properties");
        builder.startObject("id").field("type", "keyword").endObject();
        if (nested) {
            builder.startObject(NESTED_FIELD).field("type", "nested").startObject("properties");
        }
        builder.startObject(VECTOR_FIELD).field("type", "knn_vector").field("dimension", DIMENSION).field("mode", "in_memory");
        if (compressionLevel != null) {
            builder.field("compression_level", compressionLevel);
        }
        builder.startObject("method").field("name", "hnsw").field("engine", "faiss").field("space_type", "l2");
        if (fp16Clip != null) {
            builder.startObject("parameters")
                .startObject("encoder")
                .field("name", "sq")
                .startObject("parameters")
                .field("bits", 16)
                .field("type", "fp16")
                .field("clip", fp16Clip)
                .endObject()
                .endObject()
                .endObject();
        }
        builder.endObject().endObject();
        if (nested) {
            builder.endObject().endObject();
        }
        return builder.endObject().endObject().toString();
    }

    @SneakyThrows
    @SuppressWarnings("unchecked")
    private Map<String, Map<String, Object>> fetchSources() {
        final Request request = new Request("POST", "/" + INDEX_NAME + "/_search");
        request.setJsonEntity("{\"size\": " + NUM_DOCS + ", \"query\": {\"match_all\": {}}}");
        final Response response = client().performRequest(request);
        final Map<String, Object> body = createParser(
            MediaTypeRegistry.getDefaultMediaType().xContent(),
            EntityUtils.toString(response.getEntity())
        ).map();
        final Map<String, Map<String, Object>> sources = new HashMap<>();
        for (final Object hit : (List<Object>) ((Map<String, Object>) body.get("hits")).get("hits")) {
            final Map<String, Object> hitMap = (Map<String, Object>) hit;
            sources.put((String) hitMap.get("_id"), (Map<String, Object>) hitMap.get("_source"));
        }
        return sources;
    }

    @SuppressWarnings("unchecked")
    private static List<float[]> vectorsOf(final Map<String, Object> source, final boolean nested) {
        final List<float[]> vectors = new ArrayList<>();
        if (nested) {
            final Object children = source.get(NESTED_FIELD);
            if (children == null) {
                return vectors;
            }
            for (final Object child : (List<Object>) children) {
                final Object vector = ((Map<String, Object>) child).get(VECTOR_FIELD);
                if (vector != null) {
                    vectors.add(toFloatArray((List<Number>) vector));
                }
            }
        } else if (source.get(VECTOR_FIELD) != null) {
            vectors.add(toFloatArray((List<Number>) source.get(VECTOR_FIELD)));
        }
        return vectors;
    }

    private static float[] toFloatArray(final List<Number> values) {
        final float[] vector = new float[values.size()];
        for (int i = 0; i < vector.length; i++) {
            vector[i] = values.get(i).floatValue();
        }
        return vector;
    }

    private static float[] randomVector(final Random random) {
        final float[] vector = new float[DIMENSION];
        for (int i = 0; i < DIMENSION; i++) {
            vector[i] = random.nextFloat() * 20 - 10;
        }
        return vector;
    }

    private static float[] roundToFloat16(final float[] vector) {
        final float[] rounded = new float[vector.length];
        for (int i = 0; i < vector.length; i++) {
            rounded[i] = Float.float16ToFloat(Float.floatToFloat16(vector[i]));
        }
        return rounded;
    }
}

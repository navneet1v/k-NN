/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.common;

import lombok.experimental.UtilityClass;
import lombok.extern.log4j.Log4j2;
import org.apache.commons.lang3.StringUtils;
import org.apache.lucene.index.FieldInfo;
import org.apache.lucene.index.LeafReader;
import org.apache.lucene.index.VectorEncoding;
import org.opensearch.common.xcontent.XContentHelper;
import org.opensearch.core.common.bytes.BytesArray;
import org.opensearch.core.xcontent.DeprecationHandler;
import org.opensearch.core.xcontent.MediaTypeRegistry;
import org.opensearch.core.xcontent.NamedXContentRegistry;
import org.opensearch.core.xcontent.XContentParser;
import org.opensearch.common.Nullable;
import org.opensearch.index.mapper.MappedFieldType;
import org.opensearch.index.mapper.MapperService;
import org.opensearch.knn.index.SpaceType;
import org.opensearch.knn.index.VectorDataType;
import org.opensearch.knn.index.engine.KNNEngine;
import org.opensearch.knn.index.engine.MemoryOptimizedSearchSupportSpec;
import org.opensearch.knn.index.engine.faiss.SQConfig;
import org.opensearch.knn.index.engine.faiss.SQConfigParser;
import org.opensearch.knn.index.mapper.KNNVectorFieldMapper;
import org.opensearch.knn.index.mapper.KNNVectorFieldType;
import org.opensearch.knn.indices.ModelMetadata;
import org.opensearch.knn.indices.ModelUtil;

import static org.opensearch.knn.common.KNNConstants.SQ_CONFIG;
import static org.opensearch.knn.common.KNNConstants.MODEL_ID;
import static org.opensearch.knn.indices.ModelUtil.getModelMetadata;
import org.opensearch.knn.index.engine.qframe.QuantizationConfig;
import org.opensearch.knn.index.engine.qframe.QuantizationConfigParser;

import static org.opensearch.knn.common.KNNConstants.QFRAMEWORK_CONFIG;
import org.opensearch.knn.indices.ModelDao;

import java.io.IOException;
import java.util.Locale;
import java.util.Map;

import static org.opensearch.knn.common.KNNConstants.SPACE_TYPE;

/**
 * A utility class to extract information from FieldInfo and also provides utility functions to extract fieldInfo
 */
@Log4j2
@UtilityClass
public class FieldInfoExtractor {

    /**
     * Extracts KNNEngine from FieldInfo
     * @param field {@link FieldInfo}
     * @return {@link KNNEngine}
     */
    public static KNNEngine extractKNNEngine(final FieldInfo field) {
        final ModelMetadata modelMetadata = getModelMetadata(field.attributes().get(MODEL_ID));
        if (modelMetadata != null) {
            return modelMetadata.getKnnEngine();
        }
        final String engineName = field.attributes().getOrDefault(KNNConstants.KNN_ENGINE, KNNEngine.DEFAULT.getName());
        return KNNEngine.getEngine(engineName);
    }

    /**
     * Extracts VectorDataType from FieldInfo
     * @param fieldInfo {@link FieldInfo}
     * @return {@link VectorDataType}
     */
    public static VectorDataType extractVectorDataType(final FieldInfo fieldInfo) {
        String vectorDataTypeString = fieldInfo.getAttribute(KNNConstants.VECTOR_DATA_TYPE_FIELD);
        if (StringUtils.isEmpty(vectorDataTypeString)) {
            final ModelMetadata modelMetadata = ModelUtil.getModelMetadata(fieldInfo.getAttribute(KNNConstants.MODEL_ID));
            if (modelMetadata != null) {
                VectorDataType vectorDataType = modelMetadata.getVectorDataType();
                vectorDataTypeString = vectorDataType == null ? null : vectorDataType.getValue();
            } else if (fieldInfo.hasVectorValues()) {
                vectorDataTypeString = fieldInfo.getVectorEncoding() == VectorEncoding.FLOAT32
                    ? VectorDataType.FLOAT.toString()
                    : VectorDataType.BYTE.toString();
            }
        }
        return StringUtils.isNotEmpty(vectorDataTypeString) ? VectorDataType.get(vectorDataTypeString) : VectorDataType.DEFAULT;
    }

    /**
     * Extract quantization config from fieldInfo
     *
     * @param fieldInfo {@link FieldInfo}
     * @return {@link QuantizationConfig}
     */
    public static QuantizationConfig extractQuantizationConfig(final FieldInfo fieldInfo) {
        String quantizationConfigString = fieldInfo.getAttribute(QFRAMEWORK_CONFIG);
        if (StringUtils.isEmpty(quantizationConfigString)) {
            return QuantizationConfig.EMPTY;
        }
        return QuantizationConfigParser.fromCsv(quantizationConfigString);
    }

    /**
     * Checks whether the given field has a quantization framework configuration attribute.
     *
     * @param fieldInfo {@link FieldInfo}
     * @return {@code true} if the field has a non-empty {@code qframework_config} attribute, {@code false} otherwise
     */
    public static boolean hasQuantizationConfig(final FieldInfo fieldInfo) {
        final String quantizationConfigString = fieldInfo.getAttribute(QFRAMEWORK_CONFIG);
        return StringUtils.isEmpty(quantizationConfigString) == false;
    }

    /**
     * Checks whether a field is a k-NN vector field that supports memory-optimized search.
     *
     * @param fieldInfo     the field metadata
     * @param mapperService the mapper service for resolving the field's mapped type
     * @param indexName     the index name, passed to the support-spec check
     * @return {@code true} if the field is eligible for memory-optimized search warmup
     */
    public static boolean isMemoryOptimizedSearchField(
        final FieldInfo fieldInfo,
        final MapperService mapperService,
        final String indexName
    ) {
        if (fieldInfo.attributes().containsKey(KNNVectorFieldMapper.KNN_FIELD) == false) {
            return false;
        }
        final MappedFieldType fieldType = mapperService.fieldType(fieldInfo.getName());
        return fieldType instanceof KNNVectorFieldType knnFieldType
            && MemoryOptimizedSearchSupportSpec.isSupportedFieldType(knnFieldType, indexName);
    }

    /**
     * Whether the field has an fp16 {@code sq} encoder with {@code clip} enabled, read from the library parameters the mapper
     * stores in the {@link KNNConstants#PARAMETERS} attribute. This runs while the segment is opened, so an attribute that
     * can't be parsed is logged and treated as clip enabled, which makes derived source keep reading the flat vectors.
     *
     * @param fieldInfo {@link FieldInfo}
     * @return {@code true} if the encoder of the field clips its vectors to the fp16 range, or if the attribute can't be parsed
     */
    @SuppressWarnings("unchecked")
    public static boolean isFP16ClipEnabled(final FieldInfo fieldInfo) {
        final String parameters = fieldInfo.getAttribute(KNNConstants.PARAMETERS);
        if (StringUtils.isEmpty(parameters)) {
            return false;
        }
        final Map<String, Object> libraryParameters;
        try (
            XContentParser parser = XContentHelper.createParser(
                NamedXContentRegistry.EMPTY,
                DeprecationHandler.THROW_UNSUPPORTED_OPERATION,
                new BytesArray(parameters),
                MediaTypeRegistry.getDefaultMediaType()
            )
        ) {
            libraryParameters = parser.map();
        } catch (IOException | RuntimeException e) {
            log.warn(
                "Unable to parse the [{}] attribute of field [{}], treating clip as enabled",
                KNNConstants.PARAMETERS,
                fieldInfo.getName(),
                e
            );
            return true;
        }
        if (libraryParameters.get(KNNConstants.PARAMETERS) instanceof Map<?, ?> methodParameters
            && methodParameters.get(KNNConstants.METHOD_ENCODER_PARAMETER) instanceof Map<?, ?> encoder
            && encoder.get(KNNConstants.PARAMETERS) instanceof Map<?, ?> encoderParameters) {
            return Boolean.TRUE.equals(encoderParameters.get(KNNConstants.FAISS_SQ_CLIP));
        }
        return false;
    }

    /**
     * Check for a field to be ADC or not
     * @param fieldInfo {@link FieldInfo}
     * @return true if the field is ADC, false otherwise
     */
    public static boolean isAdc(final FieldInfo fieldInfo) {
        final QuantizationConfig quantizationConfig = FieldInfoExtractor.extractQuantizationConfig(fieldInfo);
        return quantizationConfig.isEnableADC();
    }

    /**
     * Get the space type for the given field info.
     *
     * @param modelDao ModelDao instance to retrieve model metadata
     * @param fieldInfo FieldInfo instance to extract space type from
     * @return SpaceType for the given field info
     */
    public static SpaceType getSpaceType(final ModelDao modelDao, final FieldInfo fieldInfo) {
        final String spaceTypeString = fieldInfo.getAttribute(SPACE_TYPE);
        if (StringUtils.isNotEmpty(spaceTypeString)) {
            return SpaceType.getSpace(spaceTypeString);
        }

        final String modelId = fieldInfo.getAttribute(MODEL_ID);
        if (StringUtils.isNotEmpty(modelId)) {
            return getSpaceTypeFromModel(modelDao, modelId);
        }
        if (fieldInfo.getVectorSimilarityFunction() != null) {
            return SpaceType.getSpace(fieldInfo.getVectorSimilarityFunction());
        }
        throw new IllegalArgumentException(
            String.format(Locale.ROOT, "Unable to find the Space Type from Field Info attribute for field %s", fieldInfo.getName())
        );

    }

    private static SpaceType getSpaceTypeFromModel(final ModelDao modelDao, final String modelId) {
        final ModelMetadata modelMetadata = modelDao.getMetadata(modelId);
        if (modelMetadata == null) {
            throw new IllegalArgumentException(String.format(Locale.ROOT, "Unable to find the model metadata for model id %s", modelId));
        }
        return modelMetadata.getSpaceType();
    }

    /**
     * Get the field info for the given field name, do a null check on the fieldInfo, as this function can return null,
     * if the field is not found.
     * @param leafReader {@link LeafReader}
     * @param fieldName {@link String}
     * @return {@link FieldInfo}
     */
    public static @Nullable FieldInfo getFieldInfo(final LeafReader leafReader, final String fieldName) {
        return leafReader.getFieldInfos().fieldInfo(fieldName);
    }

    /**
     * Check if the field has an SQ encoder config attribute.
     *
     * @param fieldInfo {@link FieldInfo}
     * @return true if the field has an sq_config attribute
     */
    public static boolean isSQField(final FieldInfo fieldInfo) {
        return StringUtils.isNotEmpty(fieldInfo.getAttribute(SQ_CONFIG));
    }

    /**
     * Extract the SQ config from the field attribute.
     *
     * @param fieldInfo {@link FieldInfo}
     * @return {@link SQConfig}, or {@link SQConfig#EMPTY} if not present
     */
    public static SQConfig extractSQConfig(final FieldInfo fieldInfo) {
        String configString = fieldInfo.getAttribute(SQ_CONFIG);
        if (StringUtils.isEmpty(configString)) {
            return SQConfig.EMPTY;
        }
        return SQConfigParser.fromCsv(configString);
    }
}

// Static owner/consumer counts from the pinned V4.1 inference configuration.
// Native cache storage is modeled separately from attention reads and execution.
export const DEEPSEEK_V41_APPROXIMATION = {
  ced: { encoderLayers: 20, encoderActiveParamsB: 8, replayTokens: 128 },
  ngramLookupParamsPerToken: 2 * 3 * 8 * 256,
  kvApproximation: {
    mainDim: 512,
    indexDim: 128,
    fp4ScaleBlocks: { main: 16, index: 32 },
    groups: [
      { firstLayer: 2, layers: 18, owners: 3, indexers: 3, compression: 2 },
      { firstLayer: 20, layers: 20, owners: 1, indexers: 5, compression: 1, limitedIndexers: 4 },
    ],
    windowBytesPerToken: 40 * (512 + 512 / 32),
    windowSize: 128,
    selectedTokens: 512,
    indexHeads: 32,
    indexCandidateLimit: 2048 * 8,
  },
};

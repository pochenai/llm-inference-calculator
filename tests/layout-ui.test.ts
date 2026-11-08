import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import App from '../src/ui/App';
import type { UrlState } from '../src/ui/lib/useUrlParams';
import type { ResultsProps } from '../src/ui/components/Results';

const captured = vi.hoisted(() => ({
  state: {} as Partial<UrlState>,
  props: null as ResultsProps | null,
}));

vi.mock('../src/ui/lib/useUrlParams', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../src/ui/lib/useUrlParams')>();
  return { ...actual, useUrlState: () => [{ ...actual.URL_DEFAULTS, ...captured.state }, () => {}] };
});
vi.mock('../src/ui/components/Results', () => ({
  Results: (props: ResultsProps) => { captured.props = props; return null; },
}));

function render(state: Partial<UrlState>): ResultsProps {
  captured.state = state;
  captured.props = null;
  renderToStaticMarkup(createElement(App));
  return captured.props!;
}

describe('layout overrides', () => {
  beforeEach(() => vi.stubGlobal('localStorage', { getItem: () => null }));
  afterEach(() => vi.unstubAllGlobals());
  const scenario: Partial<UrlState> = {
    modelId: 'qwen3_6_35b_a3b', gpuId: 'l4', numGpus: 8,
    batchSize: 1000, flashAttention: true,
    layoutOverride: { tp: 1, pp: 8, ep: 1, dp: 1 },
  };

  it('reproduces the reported link and ignores a saved layout after EP changes', () => {
    const original = render(scenario);
    expect(original.layoutIsOverride).toBe(true);
    expect(original.result.ok && original.result.value.feasible).toBe(false);
    const changed = render({ ...scenario, ep: 2 });
    expect(changed.layoutIsOverride).toBe(false);
    expect(changed.spec.layout).toEqual({ tp: 8, pp: 1, ep: 2, dp: 1 });
    expect(changed.result.ok && changed.result.value.feasible).toBe(false);
    const fits = render({ ...scenario, ep: 2, batchSize: 950 });
    expect(fits.result.ok && fits.result.value.feasible).toBe(true);
  });

  it('ignores a saved layout that disagrees with the requested DP', () => {
    const changed = render({ ...scenario, dp: 2 });
    expect(changed.layoutIsOverride).toBe(false);
    expect(changed.spec.layout.dp).toBe(2);
  });

  it('checks saved EP and DP independently for both PD pools', () => {
    const changed = render({ ...scenario, disaggOn: true, ep: 2,
      prefillGpus: 4, decodeGpus: 4, decodeDp: 2,
      prefillLayoutOverride: { tp: 1, pp: 4, ep: 1, dp: 1 },
      decodeLayoutOverride: { tp: 4, pp: 1, ep: 2, dp: 1 },
    });
    expect(changed.prefillLayoutIsOverride).toBe(false);
    expect(changed.decodeLayoutIsOverride).toBe(false);
    expect(changed.spec.disagg!.prefillLayout.ep).toBe(2);
    expect(changed.spec.disagg!.decodeLayout).toEqual({ tp: 2, pp: 1, ep: 2, dp: 2 });
  });
});

export type ProfileId = 'demo_a' | 'demo_b';
export type View = 'assistant' | 'model' | 'about';
export interface WorkerFeatures {
  age: number; sex: string; bmi_category: string; smoking_status: string;
  asthma_history: number; copd: number; hypertension: number; diabetes: number;
}
export const PROFILES: Record<ProfileId, WorkerFeatures> = {
  demo_a: { age: 35, sex: 'Female', bmi_category: 'Normal', smoking_status: 'Never smoker',
    asthma_history: 0, copd: 0, hypertension: 0, diabetes: 0 },
  demo_b: { age: 50, sex: 'Male', bmi_category: 'Overweight', smoking_status: 'Former smoker',
    asthma_history: 1, copd: 0, hypertension: 1, diabetes: 0 },
};
export interface Source {
  citation: number; id: string; title: string; publisher?: string;
  url: string; reviewed_on?: string; jurisdiction?: string;
}
export interface ShapFeature { feature: string; shap_value: number; }
export interface Explanation {
  units: string; baseline: number; model_output: number;
  top_features: ShapFeature[]; other_features_sum?: number; note?: string;
}
export interface Prediction {
  target: string; probability: number; interpretation?: string;
  explanation?: Explanation; research_only?: boolean;
}
export interface Guidance {
  status: string; answer: string; sources: Source[];
  model?: string; backend?: string; note?: string;
}
export interface ToolResult {
  tool: string; status: string; detail?: string;
  result?: Prediction | Guidance;
}
export interface AgentResult {
  status: 'answered' | 'partial' | 'not_answered'; answer: string;
  sources: Source[]; tool_results: ToolResult[]; stop_reason: string;
  model: string; demo_profile: ProfileId | null; note?: string;
  requires_human_review?: boolean; research_only?: boolean;
}
export interface ChatTurn {
  id: number; question: string; profile: ProfileId | null;
  response?: AgentResult; error?: string; elapsed?: number;
}
export function isPrediction(result: unknown): result is Prediction {
  if (typeof result !== 'object' || result === null) return false;
  const x = result as Partial<Prediction>;
  return typeof x.probability === 'number' && Number.isFinite(x.probability) &&
    x.probability >= 0 && x.probability <= 1;
}
export function extractPrediction(result: AgentResult | undefined): Prediction | undefined {
  const valid = (result?.tool_results ?? []).filter(t => t.status === 'ok' && isPrediction(t.result));
  const explain = valid.find(t => t.tool === 'explain_prediction');
  const chosen = explain ?? valid.find(t => t.tool === 'predict_absence');
  return isPrediction(chosen?.result) ? chosen.result : undefined;
}
const TOOL_LABELS: Record<string, string> = {
  predict_absence: 'Historical classifier', explain_prediction: 'SHAP explanation',
  search_guidance: 'Knowledge retrieval + LLM', rejected: 'Rejected tool request',
};
export function toolLabel(tool: string): string { return TOOL_LABELS[tool] ?? 'Unknown tool'; }
export function cleanFeature(feature: string): string {
  return feature.replace(/^[^_]+__/, '').replace(/_/g, ' ');
}
export function featureWidth(value: number, all: ShapFeature[]): number {
  const max = Math.max(0, ...all.map(f => Math.abs(f.shap_value)));
  return max === 0 ? 0 : Math.min(50, 50 * Math.abs(value) / max);
}
export function allowedSource(url: string): boolean {
  try {
    const parsed = new URL(url);
    return parsed.protocol === 'https:' && !parsed.username && !parsed.password &&
      ['hse.gov.uk','www.hse.gov.uk','acas.org.uk','www.acas.org.uk'].includes(parsed.hostname);
  } catch { return false; }
}
export function statusLabel(status: string): string {
  return ({answered:'Answer returned', partial:'Partial result', not_answered:'No supported answer',
    insufficient_evidence:'Insufficient evidence'} as Record<string,string>)[status] ?? status;
}

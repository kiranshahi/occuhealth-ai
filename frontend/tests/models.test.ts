import test from 'node:test';
import assert from 'node:assert/strict';
import { allowedSource, cleanFeature, featureWidth, isPrediction, extractPrediction, PROFILES } from '../src/app/models.ts';
import type { AgentResult } from '../src/app/models.ts';

test('only linked public original guidance domains allowed', () => {
  assert.equal(allowedSource('https://www.hse.gov.uk/stress/'), true);
  assert.equal(allowedSource('https://www.acas.org.uk/returning-to-work-after-absence'), true);
  assert.equal(allowedSource('javascript:alert(1)'), false);
  assert.equal(allowedSource('https://www.hse.gov.uk.evil.example/'), false);
  assert.equal(allowedSource('http://www.hse.gov.uk/'), false);
});
test('probability is finite and bounded', () => {
  assert.equal(isPrediction({probability: 0.4}), true);
  for (const probability of [NaN, Infinity, -1, 1.2, '42']) assert.equal(isPrediction({probability}), false);
});
test('selects successful explanation over prediction; ignores failed tools', () => {
  const result = {tool_results:[
    {tool:'predict_absence',status:'ok',result:{probability:.4}},
    {tool:'explain_prediction',status:'ok',result:{probability:.5,explanation:{units:'log_odds'}}},
    {tool:'explain_prediction',status:'error',result:{probability:.9}}
  ]} as AgentResult;
  assert.equal(extractPrediction(result)?.probability,.5);
  assert.equal(extractPrediction(undefined),undefined);
});
test('signed SHAP bar lengths are scaled, bounded and zero-safe', () => {
  const f = [{feature:'age',shap_value:-.8},{feature:'sex',shap_value:.4}];
  assert.equal(featureWidth(-.8,f),50); assert.equal(featureWidth(.4,f),25);
  assert.equal(featureWidth(0,[]),0); assert.equal(featureWidth(0,[{feature:'x',shap_value:0}]),0);
  assert.equal(cleanFeature('categorical__smoking_status_Former smoker'),'smoking status Former smoker');
});
test('two fixed synthetic profiles match the backend schema', () => {
  assert.deepEqual(Object.keys(PROFILES), ['demo_a','demo_b']);
  assert.equal(Object.keys(PROFILES.demo_a).length,8);
  assert.equal(PROFILES.demo_b.asthma_history,1);
});

import { ChangeDetectionStrategy, Component, computed, inject, signal } from '@angular/core';
import { DecimalPipe, PercentPipe } from '@angular/common';
import { HttpErrorResponse } from '@angular/common/http';
import { finalize } from 'rxjs';
import { ApiService } from './api.service';
import { AgentResult, ChatTurn, ProfileId, PROFILES, Prediction, View,
  allowedSource, cleanFeature, extractPrediction, featureWidth, isPrediction,
  statusLabel, toolLabel } from './models';

@Component({
  selector: 'app-root',
  imports: [DecimalPipe, PercentPipe],
  templateUrl: './app.component.html',
  styleUrl: './app.component.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class AppComponent {
  readonly api = inject(ApiService);
  readonly view = signal<View>('assistant');
  readonly question = signal('');
  readonly profile = signal<ProfileId | null>(null);
  readonly modelProfile = signal<ProfileId>('demo_a');
  readonly turns = signal<ChatTurn[]>([]);
  readonly selectedTurn = signal<number | null>(null);
  readonly busy = signal(false);
  readonly modelBusy = signal(false);
  readonly modelError = signal('');
  readonly modelResult = signal<Prediction | undefined>(undefined);
  readonly current = computed(() => this.turns().find(t => t.id === this.selectedTurn()));
  readonly response = computed(() => this.current()?.response);
  readonly chatPrediction = computed(() => extractPrediction(this.response()));
  readonly displayedPrediction = computed(() => this.view() === 'model' ? this.modelResult() : this.chatPrediction());
  readonly profileDetails = computed(() => PROFILES[this.modelProfile()]);
  readonly canSend = computed(() => !this.busy() && !!this.question().trim() && this.question().length <= 1000);
  readonly suggestions = [
    'How can employers support a phased return after sickness absence?',
    'What is the purpose of workplace health surveillance?',
    'How can employers manage work-related stress?',
    'Who should keep confidential clinical records?',
  ];
  readonly profiles = [
    {id: 'demo_a' as const, name: 'Fictional profile A', subtitle: '35 years • never smoker'},
    {id: 'demo_b' as const, name: 'Fictional profile B', subtitle: '50 years • former smoker'},
  ];
  readonly viewOptions = [
    {id: 'assistant' as const, label: 'Agentic AI', icon: 'cognition_2'},
    {id: 'model' as const, label: 'Predictive Model', icon: 'finance_mode'},
  ];
  readonly toolLabel = toolLabel;
  readonly statusLabel = statusLabel;
  readonly cleanFeature = cleanFeature;
  readonly featureWidth = featureWidth;
  readonly allowedSource = allowedSource;
  private nextId = 1;

  chooseView(view: View) { this.view.set(view); }
  setProfile(value: string) {
    this.profile.set(value === 'demo_a' || value === 'demo_b' ? value : null);
  }
  chooseProfile(profile: ProfileId) {
    if (this.modelBusy()) return;
    this.modelProfile.set(profile);
    this.modelResult.set(undefined);
    this.modelError.set('');
  }
  fillQuestion(text: string) { this.question.set(text); }
  prepareCombinedDemo() {
    this.profile.set('demo_b');
    this.fillQuestion('Explain the classifier output for the selected fictional profile and give general guidance on managing workplace stress.');
  }
  clearChat() {
    if (!this.busy()) { this.turns.set([]); this.selectedTurn.set(null); }
  }
  send() {
    if (!this.canSend()) return;
    const question = this.question().trim();
    const profile = this.profile();
    const id = this.nextId++;
    const start = performance.now();
    this.turns.update(turns => [...turns, {id, question, profile}]);
    this.selectedTurn.set(id);
    this.question.set('');
    this.busy.set(true);
    this.api.ask(question, profile).pipe(finalize(() => this.busy.set(false))).subscribe({
      next: response => {
        if (!response || typeof response.answer !== 'string' || !Array.isArray(response.tool_results) || !Array.isArray(response.sources)) {
          this.updateTurn(id, {error: 'The API returned an unexpected response. Check the agent version.'});
          return;
        }
        this.updateTurn(id, {response, elapsed: (performance.now() - start)/1000});
      },
      error: error => this.updateTurn(id, {error: this.errorMessage(error), elapsed: (performance.now() - start)/1000}),
    });
  }
  runModel() {
    if (this.modelBusy()) return;
    this.modelBusy.set(true);
    this.modelError.set('');
    this.modelResult.set(undefined);
    this.api.explain(this.modelProfile()).pipe(finalize(() => this.modelBusy.set(false))).subscribe({
      next: result => {
        if (!isPrediction(result) || !result.explanation || !Array.isArray(result.explanation.top_features)) {
          this.modelError.set('The API did not return the expected classifier and SHAP explanation.');
          return;
        }
        this.modelResult.set(result);
      },
      error: error => this.modelError.set(this.errorMessage(error)),
    });
  }
  private updateTurn(id: number, patch: Partial<ChatTurn>) {
    this.turns.update(turns => turns.map(turn => turn.id === id ? {...turn, ...patch} : turn));
  }
  private errorMessage(error: unknown): string {
    if (error instanceof HttpErrorResponse) {
      if (error.status === 0 || error.status === 502 || error.status === 504) return 'Cannot reach FastAPI. Check that Uvicorn is running on port 8000.';
      const detail = error.error?.detail;
      if (typeof detail === 'string') return detail;
      if (error.status === 422) return 'The API rejected this request. Check the request schema.';
      if (error.status === 404) return 'Endpoint not found. Check that the agent router is mounted.';
      return 'The backend returned an error. Check the FastAPI and Ollama logs.';
    }
    return 'The request timed out or failed. Check your local backend and try again.';
  }
}

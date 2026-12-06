import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { timeout } from 'rxjs';
import { AgentResult, Prediction, ProfileId, PROFILES } from './models';

@Injectable({ providedIn: 'root' })
export class ApiService {
  private readonly http = inject(HttpClient);
  ask(question: string, profile: ProfileId | null) {
    return this.http.post<AgentResult>('/agent/ask', { question, demo_profile: profile })
      .pipe(timeout(600_000));
  }
  explain(profile: ProfileId) {
    return this.http.post<Prediction>('/explain', PROFILES[profile]).pipe(timeout(120_000));
  }
}

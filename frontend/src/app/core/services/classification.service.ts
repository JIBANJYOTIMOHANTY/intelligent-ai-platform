import { Injectable } from '@angular/core';
import { Observable, delay, of } from 'rxjs';

import {
  ClassificationRequest,
  ClassificationResponse,
} from '../models/classification.model';

@Injectable({
  providedIn: 'root',
})
export class ClassificationService {

  classify(
    request: ClassificationRequest,
  ): Observable<ClassificationResponse> {

    const response: ClassificationResponse =
      request.model === 'distilbert'
        ? {
            predictedCategory: 'business',
            confidence: 0.6915,
            probabilities: {
              business: 0.6915,
              entertainment: 0.0123,
              politics: 0.2596,
              sport: 0.0182,
              tech: 0.0184,
            },
            model: 'distilbert',
          }
        : {
            predictedCategory: 'business',
            confidence: null,
            probabilities: null,
            model: 'linear-svc',
          };

    return of(response).pipe(delay(800));
  }
}
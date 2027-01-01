import { Injectable } from '@angular/core';
import { Observable, delay, of } from 'rxjs';

import {
  BatchClassificationRequest,
  BatchClassificationResponse,
} from '../models/classification.model';

@Injectable({
  providedIn: 'root',
})
export class BatchClassificationService {

  classifyBatch(
    request: BatchClassificationRequest,
  ): Observable<BatchClassificationResponse> {

    const categories = [
      'business',
      'sport',
      'tech',
      'entertainment',
      'politics',
    ] as const;

    const predictions = request.texts.map((_, index) => {
      const predictedCategory = categories[index % categories.length];

      if (request.model === 'linear-svc') {
        return {
          predictedCategory,
          confidence: null,
          probabilities: null,
          model: request.model,
        };
      }

      return {
        predictedCategory,
        confidence: 0.92,
        probabilities: {
          business: predictedCategory === 'business' ? 0.92 : 0.02,
          entertainment: predictedCategory === 'entertainment' ? 0.92 : 0.02,
          politics: predictedCategory === 'politics' ? 0.92 : 0.02,
          sport: predictedCategory === 'sport' ? 0.92 : 0.02,
          tech: predictedCategory === 'tech' ? 0.92 : 0.02,
        },
        model: request.model,
      };
    });

    return of({
      predictions,
      totalDocuments: request.texts.length,
      successfulDocuments: predictions.length,
    }).pipe(delay(1000));
  }
}
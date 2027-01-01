import { Injectable } from '@angular/core';
import { Observable, delay, of } from 'rxjs';
import { ClassificationHistory } from '../models/history.model';

@Injectable({
  providedIn: 'root',
})
export class HistoryService {
  getHistory(): Observable<ClassificationHistory[]> {
    const history: ClassificationHistory[] = [
      {
        id: 'hist-001',
        documentPreview:
          'The government announced new economic policies to support businesses and improve employment.',
        predictedCategory: 'business',
        model: 'distilbert',
        confidence: 0.96,
        createdAt: '2027-01-01T10:30:00Z',
      },
      {
        id: 'hist-002',
        documentPreview:
          'The football team secured a dramatic victory in the championship final.',
        predictedCategory: 'sport',
        model: 'linear-svc',
        confidence: null,
        createdAt: '2027-01-01T09:45:00Z',
      },
      {
        id: 'hist-003',
        documentPreview:
          'The latest smartphone introduces significant improvements in artificial intelligence.',
        predictedCategory: 'tech',
        model: 'distilbert',
        confidence: 0.93,
        createdAt: '2026-12-31T16:20:00Z',
      },
    ];

    return of(history).pipe(delay(500));
  }
}
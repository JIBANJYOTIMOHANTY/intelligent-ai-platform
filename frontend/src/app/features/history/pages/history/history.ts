import { Component, inject, signal } from '@angular/core';
import { HistoryService } from '../../../../core/services/history.service';
import { ClassificationHistory } from '../../../../core/models/history.model';

@Component({
  selector: 'app-history',
  imports: [],
  templateUrl: './history.html',
  styleUrl: './history.scss',
})
export class History {
  private readonly historyService = inject(HistoryService);

  readonly history = signal<ClassificationHistory[]>([]);
  readonly isLoading = signal(true);
  readonly errorMessage = signal<string | null>(null);

  constructor() {
    this.loadHistory();
  }

  loadHistory(): void {
    this.isLoading.set(true);
    this.errorMessage.set(null);

    this.historyService.getHistory().subscribe({
      next: (records) => {
        this.history.set(records);
        this.isLoading.set(false);
      },
      error: () => {
        this.errorMessage.set('Unable to load prediction history.');
        this.isLoading.set(false);
      },
    });
  }

  formatPercentage(value: number | null): string {
    return value === null ? 'Not available' : `${(value * 100).toFixed(2)}%`;
  }

  formatDate(value: string): string {
    return new Date(value).toLocaleString();
  }
}
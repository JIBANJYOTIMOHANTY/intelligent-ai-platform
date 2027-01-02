
import { Component, computed, inject, signal } from '@angular/core';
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

  readonly searchTerm = signal('');

  readonly filteredHistory = computed(() => {
    const query = this.searchTerm().trim().toLowerCase();

    if (!query) {
      return this.history();
    }

    return this.history().filter((record) => {
      const modelName =
        record.model === 'distilbert' ? 'distilbert' : 'linearsvc';

      return (
        record.documentPreview.toLowerCase().includes(query) ||
        record.predictedCategory.toLowerCase().includes(query) ||
        modelName.includes(query)
      );
    });
  });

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

  onSearchChange(event: Event): void {
    const input = event.target as HTMLInputElement;
    this.searchTerm.set(input.value);
  }

  formatPercentage(value: number | null): string {
    return value === null ? 'Not available' : `${(value * 100).toFixed(2)}%`;
  }

  formatDate(value: string): string {
    return new Date(value).toLocaleString();
  }
}

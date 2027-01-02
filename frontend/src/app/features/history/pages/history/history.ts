
import { Component, computed, inject, signal } from '@angular/core';
import { HistoryService } from '../../../../core/services/history.service';
import { ClassificationHistory } from '../../../../core/models/history.model';
import {
  ClassificationModel,
  DocumentCategory,
} from '../../../../core/models/classification.model';

type HistorySortOrder = 'latest' | 'oldest';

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
  readonly selectedCategory = signal<DocumentCategory | 'all'>('all');
  readonly selectedModel = signal<ClassificationModel | 'all'>('all');
  readonly sortOrder = signal<HistorySortOrder>('latest');

  readonly filteredHistory = computed(() => {
    const query = this.searchTerm().trim().toLowerCase();
    const category = this.selectedCategory();
    const model = this.selectedModel();
    const sortOrder = this.sortOrder();

    return this.history()
      .filter((record) => {
        const modelName =
          record.model === 'distilbert' ? 'distilbert' : 'linearsvc';

        const matchesSearch =
          !query ||
          record.documentPreview.toLowerCase().includes(query) ||
          record.predictedCategory.toLowerCase().includes(query) ||
          modelName.includes(query);

        const matchesCategory =
          category === 'all' || record.predictedCategory === category;

        const matchesModel =
          model === 'all' || record.model === model;

        return matchesSearch && matchesCategory && matchesModel;
      })
      .sort((a, b) => {
        const dateA = new Date(a.createdAt).getTime();
        const dateB = new Date(b.createdAt).getTime();

        return sortOrder === 'latest'
          ? dateB - dateA
          : dateA - dateB;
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

  onCategoryChange(event: Event): void {
    const select = event.target as HTMLSelectElement;
    this.selectedCategory.set(
      select.value as DocumentCategory | 'all',
    );
  }

  onModelChange(event: Event): void {
    const select = event.target as HTMLSelectElement;
    this.selectedModel.set(
      select.value as ClassificationModel | 'all',
    );
  }

  onSortChange(event: Event): void {
    const select = event.target as HTMLSelectElement;
    this.sortOrder.set(select.value as HistorySortOrder);
  }

  formatPercentage(value: number | null): string {
    return value === null ? 'Not available' : `${(value * 100).toFixed(2)}%`;
  }

  formatDate(value: string): string {
    return new Date(value).toLocaleString();
  }
}

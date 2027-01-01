import { Component, computed, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';

import { BatchClassificationService } from '../../../../core/services/batch-classification.service';
import {
  BatchClassificationResponse,
  ClassificationModel,
  DocumentCategory
} from '../../../../core/models/classification.model';

@Component({
  selector: 'app-batch-classification',
  imports: [FormsModule],
  templateUrl: './batch-classification.html',
  styleUrl: './batch-classification.scss',
})
export class BatchClassification {
  private readonly batchClassificationService = inject(
    BatchClassificationService,
  );

  protected selectedModel: ClassificationModel = 'distilbert';

  protected readonly documents = signal<string[]>(['']);

  protected readonly isLoading = signal(false);
  protected readonly errorMessage = signal<string | null>(null);
  protected readonly result = signal<BatchClassificationResponse | null>(null);

  protected readonly categoryCounts = computed(() => {
    const counts: Record<DocumentCategory, number> = {
      business: 0,
      entertainment: 0,
      politics: 0,
      sport: 0,
      tech: 0,
    };

    this.result()?.predictions.forEach((prediction) => {
      counts[prediction.predictedCategory]++;
    });

    return counts;
  });

  protected readonly maxDocuments = 20;
  protected readonly minCharacters = 10;

  protected readonly validationMessage = computed(() => {
    const documents = this.documents();

    if (documents.length > this.maxDocuments) {
      return 'Maximum 20 documents are allowed.';
    }

    const hasShortDocument = documents.some((document) => {
      const text = document.trim();
      return text.length > 0 && text.length < this.minCharacters;
    });

    if (hasShortDocument) {
      return 'Every non-empty document must contain at least 10 characters.';
    }

    if (!documents.some((document) => document.trim().length > 0)) {
      return 'Enter at least one document.';
    }

    return null;
  });

  protected addDocument(): void {
    if (this.documents().length >= this.maxDocuments) {
      return;
    }

    this.documents.update((documents) => [...documents, '']);
  }

  protected removeDocument(index: number): void {
    if (this.documents().length <= 1) {
      return;
    }

    this.documents.update((documents) =>
      documents.filter((_, currentIndex) => currentIndex !== index),
    );
  }

  protected updateDocument(index: number, value: string): void {
    this.documents.update((documents) =>
      documents.map((document, currentIndex) =>
        currentIndex === index ? value : document,
      ),
    );
  }

  protected classifyBatch(): void {

    if (!this.canClassify) {
      this.errorMessage.set(
        this.validationMessage() ?? 'Please check your document inputs.',
      );
      return;
    }

    const texts = this.documents()
      .map((document) => document.trim())
      .filter((document) => document.length > 0);

    if (
      texts.length === 0 ||
      texts.some((text) => text.length < this.minCharacters) ||
      this.isLoading()
    ) {
      this.errorMessage.set(
        'Enter at least one document, with a minimum of 10 characters per document.',
      );
      return;
    }

    this.isLoading.set(true);
    this.errorMessage.set(null);
    this.result.set(null);

    this.batchClassificationService
      .classifyBatch({
        texts,
        model: this.selectedModel,
      })
      .subscribe({
        next: (response) => {
          this.result.set(response);
          this.isLoading.set(false);
        },
        error: () => {
          this.errorMessage.set('Batch classification failed. Please try again.');
          this.isLoading.set(false);
        },
      });
  }

  protected formatPercentage(value: number): string {
    return `${(value * 100).toFixed(2)}%`;
  }

  protected get canClassify(): boolean {
    return !this.isLoading() && this.validationMessage() === null;
  }
}
import { Component, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';

import { ClassificationService } from '../../../../core/services/classification.service';
import {
  ClassificationModel,
  ClassificationResponse,
} from '../../../../core/models/classification.model';

@Component({
  selector: 'app-classification',
  imports: [FormsModule],
  templateUrl: './classification.html',
  styleUrl: './classification.scss',
})
export class Classification {
  private readonly classificationService = inject(ClassificationService);

  protected selectedModel: ClassificationModel = 'distilbert';
  protected documentText = '';

  protected readonly isLoading = signal(false);
  protected readonly errorMessage = signal<string | null>(null);
  protected readonly result = signal<ClassificationResponse | null>(null);

  protected readonly maxCharacters = 10000;

  protected get characterCount(): number {
    return this.documentText.length;
  }

  protected classifyDocument(): void {
    const text = this.documentText.trim();

    if (text.length < 10 || this.isLoading()) {
      return;
    }

    this.isLoading.set(true);
    this.errorMessage.set(null);
    this.result.set(null);

    this.classificationService
      .classify({
        text,
        model: this.selectedModel,
      })
      .subscribe({
        next: (response) => {
          this.result.set(response);
          this.isLoading.set(false);
        },
        error: () => {
          this.errorMessage.set('Classification failed. Please try again.');
          this.isLoading.set(false);
        },
      });
  }

  protected formatPercentage(value: number): string {
    return `${(value * 100).toFixed(2)}%`;
  }

  protected readonly categories = [
    'business',
    'entertainment',
    'politics',
    'sport',
    'tech',
  ] as const;
}
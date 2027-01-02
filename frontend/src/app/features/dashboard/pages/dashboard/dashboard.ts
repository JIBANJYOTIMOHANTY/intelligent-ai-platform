
import { Component } from '@angular/core';
import { RouterLink } from '@angular/router';

interface ModelSummary {
  name: string;
  type: string;
  accuracy: string;
  description: string;
  icon: string;
}

@Component({
  selector: 'app-dashboard',
  imports: [RouterLink],
  templateUrl: './dashboard.html',
  styleUrl: './dashboard.scss',
})
export class Dashboard {
  protected readonly categories = [
    'Business',
    'Entertainment',
    'Politics',
    'Sport',
    'Tech',
  ];

  protected readonly models: ModelSummary[] = [
    {
      name: 'DistilBERT',
      type: 'Transformer',
      accuracy: '98.20%',
      description:
        'Fine-tuned transformer for contextual document classification.',
      icon: 'neurology',
    },
    {
      name: 'LinearSVC',
      type: 'Traditional ML',
      accuracy: '96.71%',
      description:
        'TF-IDF-based classification with a linear support vector machine.',
      icon: 'psychology',
    },
  ];

  protected readonly batchRequestLimit = 20;

  protected get modelCount(): number {
    return this.models.length;
  }

  protected get categoryCount(): number {
    return this.categories.length;
  }
}

import { Component } from '@angular/core';

import { DocumentCategory } from '../../../../core/models/classification.model';

interface ModelMetric {
  label: string;
  value: string;
}

interface ModelMetadata {
  id: string;
  name: string;
  type: string;
  description: string;
  accuracy: string;
  macroF1: string;
  metrics: ModelMetric[];
  strengths: string[];
}

@Component({
  selector: 'app-model-information',
  imports: [],
  templateUrl: './model-information.html',
  styleUrl: './model-information.scss',
})
export class ModelInformation {
  protected readonly categories: DocumentCategory[] = [
    'business',
    'entertainment',
    'politics',
    'sport',
    'tech',
  ];

  protected readonly models: ModelMetadata[] = [
    {
      id: 'distilbert',
      name: 'DistilBERT',
      type: 'Transformer-based NLP',
      description:
        'A distilled transformer model fine-tuned for five-category news and document classification.',
      accuracy: '98.20%',
      macroF1: '98.19%',
      metrics: [
        { label: 'Accuracy', value: '98.20%' },
        { label: 'Macro Precision', value: '98.32%' },
        { label: 'Macro Recall', value: '98.08%' },
        { label: 'Macro F1-score', value: '98.19%' },
        { label: 'Weighted F1-score', value: '98.21%' },
      ],
      strengths: [
        'Understands contextual meaning',
        'Provides class probability estimates',
        'Strong classification performance',
      ],
    },
    {
      id: 'linear-svc',
      name: 'LinearSVC',
      type: 'Traditional Machine Learning',
      description:
        'A linear Support Vector Classifier trained using TF-IDF text features.',
      accuracy: '96.71%',
      macroF1: '96.58%',
      metrics: [
        { label: 'Accuracy', value: '96.71%' },
        { label: 'Macro F1-score', value: '96.58%' },
      ],
      strengths: [
        'Fast inference',
        'Lightweight model',
        'Efficient TF-IDF feature representation',
      ],
    },
  ];

  protected readonly modelComparison = [
    {
      label: 'Model Type',
      distilbert: 'Transformer',
      linearSVC: 'Traditional ML',
    },
    {
      label: 'Feature Extraction',
      distilbert: 'Tokenization',
      linearSVC: 'TF-IDF',
    },
    {
      label: 'Context Awareness',
      distilbert: 'Yes',
      linearSVC: 'Limited',
    },
    {
      label: 'Confidence Scores',
      distilbert: 'Available',
      linearSVC: 'Not available',
    },
    {
      label: 'Inference Cost',
      distilbert: 'Higher',
      linearSVC: 'Lower',
    },
  ];
}
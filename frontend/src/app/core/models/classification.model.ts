export type ClassificationModel = 'linear-svc' | 'distilbert';

export type DocumentCategory =
  | 'business'
  | 'entertainment'
  | 'politics'
  | 'sport'
  | 'tech';

export interface ClassificationRequest {
  text: string;
  model: ClassificationModel;
}

export interface ClassificationResponse {
  predictedCategory: DocumentCategory;
  confidence: number | null;
  probabilities: Partial<Record<DocumentCategory, number>> | null;
  model: ClassificationModel;
}

export interface BatchClassificationRequest {
  texts: string[];
  model: ClassificationModel;
}

export interface BatchClassificationResponse {
  predictions: ClassificationResponse[];
  totalDocuments: number;
  successfulDocuments: number;
}
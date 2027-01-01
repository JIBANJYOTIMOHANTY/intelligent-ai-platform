import {
  ClassificationModel,
  DocumentCategory,
} from './classification.model';

export interface ClassificationHistory {
  id: string;
  documentPreview: string;
  predictedCategory: DocumentCategory;
  model: ClassificationModel;
  confidence: number | null;
  createdAt: string;
}
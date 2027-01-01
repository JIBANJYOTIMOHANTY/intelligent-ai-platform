
import { Routes } from '@angular/router';
import { MainLayoutComponent } from './layout/main-layout/main-layout';

export const routes: Routes = [
  {
    path: '',
    component: MainLayoutComponent,
    children: [
      {
        path: '',
        redirectTo: 'dashboard',
        pathMatch: 'full',
      },
      {
        path: 'dashboard',
        loadComponent: () =>
          import('./features/dashboard/pages/dashboard/dashboard').then(
            (m) => m.Dashboard,
          ),
      },
      {
        path: 'classification',
        loadComponent: () =>
          import('./features/classification/pages/classification/classification').then(
            (m) => m.Classification,
          ),
      },
      {
        path: 'batch-classification',
        loadComponent: () =>
          import('./features/batch-classification/pages/batch-classification/batch-classification').then(
            (m) => m.BatchClassification,
          ),
      },
      {
        path: 'history',
        loadComponent: () =>
          import('./features/history/pages/history/history').then(
            (m) => m.History,
          ),
      },
      {
        path: 'models',
        loadComponent: () =>
          import('./features/model-information/pages/model-information/model-information').then(
            (m) => m.ModelInformation,
          ),
      },
    ],
  },
  {
    path: '**',
    redirectTo: 'dashboard',
  },
];

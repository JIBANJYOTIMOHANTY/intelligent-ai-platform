
import { Component, computed, inject, input, output } from '@angular/core';
import { NavigationEnd, Router } from '@angular/router';
import { toSignal } from '@angular/core/rxjs-interop';
import { filter, map, startWith } from 'rxjs';

interface PageInfo {
  title: string;
  description: string;
}

@Component({
  selector: 'app-topbar',
  imports: [],
  templateUrl: './topbar.html',
  styleUrl: './topbar.scss',
})
export class TopbarComponent {
  readonly menuToggle = output<void>();
  readonly isMobileMenuOpen = input(false);

  private readonly router = inject(Router);

  private readonly pageInfo = toSignal(
    this.router.events.pipe(
      filter((event) => event instanceof NavigationEnd),
      map(() => this.getPageInfo(this.router.url)),
      startWith(this.getPageInfo(this.router.url)),
    ),
    { initialValue: this.getPageInfo(this.router.url) },
  );

  protected readonly title = computed(() => this.pageInfo().title);
  protected readonly description = computed(
    () => this.pageInfo().description,
  );

  private getPageInfo(url: string): PageInfo {
    const route = url.split('?')[0].replace(/\/$/, '') || '/dashboard';

    const pages: Record<string, PageInfo> = {
      '/dashboard': {
        title: 'Dashboard',
        description: 'Overview of your document intelligence platform',
      },
      '/classification': {
        title: 'Document Classification',
        description: 'Classify individual documents using AI models',
      },
      '/batch-classification': {
        title: 'Batch Classification',
        description: 'Classify multiple documents in a single request',
      },
      '/history': {
        title: 'Classification History',
        description: 'Review your previous document classifications',
      },
      '/models': {
        title: 'Model Information',
        description: 'Explore available AI models and their performance',
      },
    };

    return pages[route] ?? {
      title: 'Document Intelligence',
      description: 'AI-powered document classification platform',
    };
  }
}

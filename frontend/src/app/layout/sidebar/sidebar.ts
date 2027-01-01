
import { Component } from '@angular/core';
import { RouterLink, RouterLinkActive } from '@angular/router';

interface NavigationItem {
  label: string;
  route: string;
  icon: string;
}

@Component({
  selector: 'app-sidebar',
  imports: [RouterLink, RouterLinkActive],
  templateUrl: './sidebar.html',
  styleUrl: './sidebar.scss',
})
export class SidebarComponent {
  protected readonly navigationItems: NavigationItem[] = [
    {
      label: 'Dashboard',
      route: '/dashboard',
      icon: 'dashboard',
    },
    {
      label: 'Classification',
      route: '/classification',
      icon: 'document_scanner',
    },
    {
      label: 'Batch Classification',
      route: '/batch-classification',
      icon: 'library_books',
    },
    {
      label: 'History',
      route: '/history',
      icon: 'history',
    },
    {
      label: 'Model Information',
      route: '/models',
      icon: 'neurology',
    },
  ];
}

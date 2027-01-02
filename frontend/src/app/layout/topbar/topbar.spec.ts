
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';

import { TopbarComponent } from './topbar';

describe('TopbarComponent', () => {
  let component: TopbarComponent;
  let fixture: ComponentFixture<TopbarComponent>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [TopbarComponent],
      providers: [provideRouter([])],
    }).compileComponents();

    fixture = TestBed.createComponent(TopbarComponent);
    component = fixture.componentInstance;
    await fixture.whenStable();
  });

  it('should create', () => {
    expect(component).toBeTruthy();
  });

  it('should display the Dashboard title by default', () => {
    expect(fixture.nativeElement.textContent).toContain('Dashboard');
  });

  it('should accept the mobile menu state', () => {
    fixture.componentRef.setInput('isMobileMenuOpen', true);
    expect(component.isMobileMenuOpen()).toBe(true);
  });
});

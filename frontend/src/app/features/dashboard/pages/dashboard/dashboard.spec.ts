
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';

import { Dashboard } from './dashboard';

describe('Dashboard', () => {
  let component: Dashboard;
  let fixture: ComponentFixture<Dashboard>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [Dashboard],
      providers: [provideRouter([])],
    }).compileComponents();

    fixture = TestBed.createComponent(Dashboard);
    component = fixture.componentInstance;
    await fixture.whenStable();
  });

  it('should create', () => {
    expect(component).toBeTruthy();
  });

  it('should display both AI models', () => {
    const content = fixture.nativeElement.textContent;

    expect(content).toContain('DistilBERT');
    expect(content).toContain('LinearSVC');
  });

  it('should display the model count', () => {
    expect(fixture.nativeElement.textContent).toContain('2');
  });

  it('should display the category count', () => {
    expect(fixture.nativeElement.textContent).toContain('5');
  });

  it('should display the batch request limit', () => {
    expect(fixture.nativeElement.textContent).toContain('20');
  });
});

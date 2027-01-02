
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';

import { MainLayoutComponent } from './main-layout';

describe('MainLayoutComponent', () => {
  let component: MainLayoutComponent;
  let fixture: ComponentFixture<MainLayoutComponent>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [MainLayoutComponent],
      providers: [provideRouter([])],
    }).compileComponents();

    fixture = TestBed.createComponent(MainLayoutComponent);
    component = fixture.componentInstance;
    await fixture.whenStable();
  });

  it('should create', () => {
    expect(component).toBeTruthy();
  });

  it('should have the mobile menu closed initially', () => {
    expect(component.isMobileMenuOpen()).toBe(false);
  });

  it('should open the mobile menu when toggled', () => {
    component.toggleMobileMenu();

    expect(component.isMobileMenuOpen()).toBe(true);
  });

  it('should close the mobile menu', () => {
    component.toggleMobileMenu();
    component.closeMobileMenu();

    expect(component.isMobileMenuOpen()).toBe(false);
  });
});
